#include "povlook.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <thread>
#include <vector>

namespace povlook {

namespace {

using LogFn = std::function<void(const std::string &)>;

// camCinematicMountedCameraMetadata as the Enhanced exe lays it out: CodeWalker's PSO layout of it up to its first-person
// settings, and 48 bytes further on from its orientation spring (checked against DEFAULT_POV_CAMERA in memory). Each
// object starts with its vtable, then the joaat of its name.
constexpr size_t NAME = 0x08;
constexpr size_t BASE_FOV = 84;
constexpr size_t MIN_PITCH = 904, MAX_PITCH = 908;
constexpr size_t FLAGS = 928;           // 8 bools, IsBehindVehicleGlass to ShouldTerminateForPitchAndHeading
constexpr size_t HEAD_INVISIBLE = 931;  // ShouldMakeFollowPedHeadInvisible: a first-person camera
constexpr size_t REL_PITCH = 936;       // AttachParentRelativePitch, min and max (deg)
constexpr size_t REL_HEADING = 976;     // AttachParentRelativeHeading, min and max (deg)
// ...ForScriptedVehAnim: the limits the camera blends to while the ped plays a scripted animation (task 0x86), as the
// hands pose is while the car is driven for the player; read every frame (DEFAULT_POV_CAMERA: heading -20..20, pitch to 5)
constexpr size_t ANIM_PITCH = 960, ANIM_HEADING = 1008;
constexpr size_t READ = 1024;
constexpr uint32_t DEFAULT_POV_CAMERA = 0x3FE7388D;  // joaat("default_pov_camera")

// camCinematicMountedCamera, the live camera: its metadata, and the heading limits it copies from it when it is made
// (pitch it reads from the metadata every frame), so a camera already running is given the new ones too. Its
// constructor's copy of them, which the camera's vtable is found from: movss xmm1, [rax+3D0h]; movss [rsi+418h], xmm1;
// the same for +3D4h/+41Ch. A little before it: lea rax, [vtable]; mov [rsi], rax; mov [rsi+230h], rdi.
constexpr size_t CAM_META = 0x230, CAM_HEADING = 0x418;
constexpr uint8_t COPY_HEADING[] = {0xF3, 0x0F, 0x10, 0x88, 0xD0, 0x03, 0x00, 0x00, 0xF3, 0x0F, 0x11, 0x8E, 0x18, 0x04, 0x00, 0x00,
                                    0xF3, 0x0F, 0x10, 0x88, 0xD4, 0x03, 0x00, 0x00, 0xF3, 0x0F, 0x11, 0x8E, 0x1C, 0x04, 0x00, 0x00};
constexpr uint8_t SET_VTABLE[] = {0x48, 0x89, 0x06, 0x48, 0x89, 0xBE, 0x30, 0x02, 0x00, 0x00};  // after lea rax, [rip+rel32]

// the widened limits; pitch is only ever widened, never narrowed
constexpr float WIDE_HEADING = 180.0f, WIDE_PITCH_DOWN = -60.0f, WIDE_PITCH_UP = 50.0f;

struct Cam {
  uintptr_t at = 0;
  uint32_t name = 0;
  float pitch[2], heading[2], minPitch, maxPitch, animPitch[2], animHeading[2];  // the game's own
};

std::thread g_scan;
std::atomic<bool> g_stop{false}, g_done{false};
std::vector<Cam> g_cams;  // written by the scan until g_done, then by the script thread alone
uintptr_t g_vtable = 0, g_camVtable = 0, g_exeLo = 0, g_exeHi = 0;
int g_mounted = 0;
std::thread g_live;  // gives running cameras the metadata's heading limits
std::thread g_probe;
bool g_started = false, g_wide = false;
std::string g_why;

int ReadFault(EXCEPTION_POINTERS *e) {
  DWORD code = e->ExceptionRecord->ExceptionCode;
  if (code == STATUS_GUARD_PAGE_VIOLATION && e->ExceptionRecord->NumberParameters >= 2) {
    void *page = reinterpret_cast<void *>(e->ExceptionRecord->ExceptionInformation[1]);
    MEMORY_BASIC_INFORMATION mbi;
    DWORD old;
    if (VirtualQuery(page, &mbi, sizeof(mbi))) VirtualProtect(page, 1, mbi.Protect | PAGE_GUARD, &old);
  }
  return code == EXCEPTION_ACCESS_VIOLATION || code == STATUS_GUARD_PAGE_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH;
}

bool Copy(void *dst, uintptr_t src, size_t n) {
  __try {
    std::memcpy(dst, reinterpret_cast<const void *>(src), n);
    return true;
  } __except (ReadFault(GetExceptionInformation())) {
    return false;
  }
}

bool Write(uintptr_t dst, const void *src, size_t n) {
  __try {
    std::memcpy(reinterpret_cast<void *>(dst), src, n);
    return true;
  } __except (ReadFault(GetExceptionInformation())) {
    return false;
  }
}

template <typename T>
T At(const uint8_t *b, size_t off) {
  T v;
  std::memcpy(&v, b + off, sizeof(T));
  return v;
}

bool Range(const uint8_t *b, size_t off, float lo, float hi) {
  float a = At<float>(b, off), c = At<float>(b, off + 4);
  return std::isfinite(a) && std::isfinite(c) && lo <= a && a <= c && c <= hi;
}

// whether the bytes read at an object fit the layout above, so nothing else is ever written to
bool Fits(const uint8_t *b) {
  float fov = At<float>(b, BASE_FOV), lo = At<float>(b, MIN_PITCH), hi = At<float>(b, MAX_PITCH);
  if (!(fov > 5.0f && fov < 130.0f) || !(lo >= -90.0f && lo <= hi && hi <= 90.0f)) return false;
  for (size_t i = FLAGS; i < FLAGS + 8; i++)
    if (b[i] > 1) return false;
  return Range(b, REL_PITCH, -180.0f, 180.0f) && Range(b, REL_HEADING, -180.0f, 180.0f) && Range(b, ANIM_PITCH, -180.0f, 180.0f) &&
         Range(b, ANIM_HEADING, -180.0f, 180.0f);
}

// each committed private read-write region of the game's, in 1 MB chunks
template <typename F>
void EachChunk(F &&f) {
  std::vector<std::pair<uintptr_t, uintptr_t>> regions;
  for (uintptr_t p = 0x10000; p < 0x7FFFFFFF0000ull && !g_stop;) {
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(reinterpret_cast<void *>(p), &mbi, sizeof(mbi))) break;
    uintptr_t lo = reinterpret_cast<uintptr_t>(mbi.BaseAddress), hi = lo + mbi.RegionSize;
    if (mbi.State == MEM_COMMIT && mbi.Type == MEM_PRIVATE && mbi.Protect == PAGE_READWRITE) regions.push_back({lo, hi});
    p = hi;
  }
  constexpr size_t CHUNK = 1 << 20;
  std::vector<uint8_t> buf(CHUNK);
  for (auto &r : regions)
    for (uintptr_t a = r.first; a < r.second && !g_stop; a += CHUNK) {
      size_t n = static_cast<size_t>(std::min<uintptr_t>(CHUNK, r.second - a));
      if (Copy(buf.data(), a, n)) f(a, buf.data(), n);
    }
}

std::string Hex(uintptr_t v) {
  char b[32];
  snprintf(b, sizeof(b), "%llx", static_cast<unsigned long long>(v));
  return b;
}

std::string Pair(const float v[2]) {
  char b[48];
  snprintf(b, sizeof(b), "%g..%g", v[0], v[1]);
  return b;
}

// the live camera's vtable, from its constructor's code (above); 0 if that is not found exactly once
uintptr_t FindCamVtable() {
  auto base = reinterpret_cast<const uint8_t *>(g_exeLo);
  auto nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + reinterpret_cast<const IMAGE_DOS_HEADER *>(base)->e_lfanew);
  const IMAGE_SECTION_HEADER *sec = IMAGE_FIRST_SECTION(nt);
  uintptr_t found = 0;
  int hits = 0;
  for (int k = 0; k < nt->FileHeader.NumberOfSections; k++, sec++) {
    if (!(sec->Characteristics & IMAGE_SCN_MEM_EXECUTE)) continue;
    const uint8_t *lo = base + sec->VirtualAddress, *hi = lo + sec->Misc.VirtualSize;
    for (const uint8_t *q = lo + 0x200; q + sizeof(COPY_HEADING) <= hi; q++) {
      if (*q != COPY_HEADING[0] || std::memcmp(q, COPY_HEADING, sizeof(COPY_HEADING))) continue;
      hits++;
      for (const uint8_t *r = q - 7; r > q - 0x200; r--) {
        if (r[0] != 0x48 || r[1] != 0x8D || r[2] != 0x05 || std::memcmp(r + 7, SET_VTABLE, sizeof(SET_VTABLE))) continue;
        int32_t rel;
        std::memcpy(&rel, r + 3, 4);
        found = reinterpret_cast<uintptr_t>(r + 7) + rel;
        break;
      }
    }
  }
  return hits == 1 && found >= g_exeLo && found < g_exeHi ? found : 0;
}

// DEFAULT_POV_CAMERA by its name gives the class's vtable; every object with it is a mounted camera, and the first-person
// ones among them are kept
void Scan(LogFn log) {
  std::vector<uint8_t> obj(READ);
  EachChunk([&](uintptr_t a, const uint8_t *b, size_t n) {
    for (size_t i = 0; i + 16 <= n && !g_vtable; i += 8) {
      uintptr_t vt = At<uintptr_t>(b, i);
      if (At<uint64_t>(b, i + NAME) != DEFAULT_POV_CAMERA || vt < g_exeLo || vt >= g_exeHi) continue;
      if (Copy(obj.data(), a + i, READ) && Fits(obj.data()) && obj[HEAD_INVISIBLE]) g_vtable = vt;
    }
  });
  if (!g_vtable) {
    g_why = "DEFAULT_POV_CAMERA not found";
    log("pov look: " + g_why + "; the game's look limits stay");
    return;
  }
  EachChunk([&](uintptr_t a, const uint8_t *b, size_t n) {
    for (size_t i = 0; i + 8 <= n; i += 8) {
      if (At<uintptr_t>(b, i) != g_vtable || !Copy(obj.data(), a + i, READ) || !Fits(obj.data())) continue;
      g_mounted++;
      if (!obj[HEAD_INVISIBLE]) continue;
      const uint8_t *o = obj.data();
      g_cams.push_back({a + i, At<uint32_t>(o, NAME), {At<float>(o, REL_PITCH), At<float>(o, REL_PITCH + 4)},
                        {At<float>(o, REL_HEADING), At<float>(o, REL_HEADING + 4)}, At<float>(o, MIN_PITCH), At<float>(o, MAX_PITCH),
                        {At<float>(o, ANIM_PITCH), At<float>(o, ANIM_PITCH + 4)}, {At<float>(o, ANIM_HEADING), At<float>(o, ANIM_HEADING + 4)}});
    }
  });
  std::map<std::string, int> kinds;
  std::string def;
  for (const Cam &c : g_cams) {
    kinds["heading " + Pair(c.heading) + " pitch " + Pair(c.pitch)]++;
    if (c.name == DEFAULT_POV_CAMERA)
      def = ", DEFAULT_POV_CAMERA heading " + Pair(c.heading) + " pitch " + Pair(c.pitch) + ", in a scripted animation heading " + Pair(c.animHeading) +
            " pitch " + Pair(c.animPitch);
  }
  std::string seen;
  for (auto &[k, n] : kinds) seen += "; " + std::to_string(n) + " x " + k;
  g_camVtable = FindCamVtable();
  log("pov look: " + std::to_string(g_cams.size()) + " first-person cameras of " + std::to_string(g_mounted) + " mounted (vtable exe+" +
      Hex(g_vtable - g_exeLo) + ", the camera's " + (g_camVtable ? "exe+" + Hex(g_camVtable - g_exeLo) : std::string("not found")) + ")" + def + seen);
}

// each running camera made from one of the first-person metadata objects is given that object's heading limits as they
// are now; the number given
int PatchLive() {
  if (!g_camVtable) return 0;
  std::map<uintptr_t, bool> metas;
  for (const Cam &c : g_cams) metas[c.at] = true;
  int set = 0;
  EachChunk([&](uintptr_t a, const uint8_t *b, size_t n) {
    for (size_t i = 0; i + 8 <= n; i += 8) {
      if (At<uintptr_t>(b, i) != g_camVtable) continue;
      uintptr_t at = a + i, meta = 0, vt = 0;
      float heading[2];
      if (!Copy(&meta, at + CAM_META, 8) || !metas.count(meta) || !Copy(heading, meta + REL_HEADING, sizeof(heading))) continue;
      if (Copy(&vt, at, 8) && vt == g_camVtable && Write(at + CAM_HEADING, heading, sizeof(heading))) set++;
    }
  });
  return set;
}

void StartLive(LogFn log) {
  if (g_live.joinable()) g_live.join();  // a change while one runs waits for it (they are rare)
  g_live = std::thread([log] {
    int set = PatchLive();
    log("pov look: " + std::to_string(set) + " running first-person camera" + (set == 1 ? "" : "s") + " given the limits too");
  });
}

// the limits written to one camera, after checking it is still the object found
bool Set(const Cam &c, bool wide) {
  uint8_t head[16];
  if (!Copy(head, c.at, sizeof(head)) || At<uintptr_t>(head, 0) != g_vtable || At<uint32_t>(head, NAME) != c.name) return false;
  float heading[2] = {wide ? -WIDE_HEADING : c.heading[0], wide ? WIDE_HEADING : c.heading[1]};
  float pitch[2] = {wide ? std::min(c.pitch[0], WIDE_PITCH_DOWN) : c.pitch[0], wide ? std::max(c.pitch[1], WIDE_PITCH_UP) : c.pitch[1]};
  float minMax[2] = {wide ? std::min(c.minPitch, pitch[0]) : c.minPitch, wide ? std::max(c.maxPitch, pitch[1]) : c.maxPitch};
  float animHeading[2] = {wide ? -WIDE_HEADING : c.animHeading[0], wide ? WIDE_HEADING : c.animHeading[1]};
  float animPitch[2] = {wide ? std::min(c.animPitch[0], pitch[0]) : c.animPitch[0], wide ? std::max(c.animPitch[1], pitch[1]) : c.animPitch[1]};
  return Write(c.at + REL_HEADING, heading, sizeof(heading)) && Write(c.at + REL_PITCH, pitch, sizeof(pitch)) &&
         Write(c.at + MIN_PITCH, minMax, sizeof(minMax)) && Write(c.at + ANIM_HEADING, animHeading, sizeof(animHeading)) &&
         Write(c.at + ANIM_PITCH, animPitch, sizeof(animPitch));
}

void Apply(bool wide, LogFn log) {
  int set = 0;
  for (const Cam &c : g_cams) set += Set(c, wide);
  g_wide = wide;
  const float pitch[2] = {WIDE_PITCH_DOWN, WIDE_PITCH_UP};
  log("pov look: " + std::string(wide ? "widened" : "the game's own limits") + " on " + std::to_string(set) + " of " + std::to_string(g_cams.size()) +
      " first-person cameras" + (wide ? ": heading all round, pitch at least " + Pair(pitch) : std::string()));
  StartLive(log);
}

}  // namespace

void Step(bool wide, LogFn log) {
  if (!g_started) {
    g_started = true;
    auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
    auto nt = reinterpret_cast<IMAGE_NT_HEADERS *>(base + reinterpret_cast<IMAGE_DOS_HEADER *>(base)->e_lfanew);
    g_exeLo = reinterpret_cast<uintptr_t>(base), g_exeHi = g_exeLo + nt->OptionalHeader.SizeOfImage;
    g_scan = std::thread([log] {
      Scan(log);
      g_done = true;
    });
  }
  if (!g_done) return;
  if (g_scan.joinable()) g_scan.join(), g_wide = false;  // the game's own until now
  if (wide != g_wide && !g_cams.empty()) Apply(wide, log);
}

std::string State() {
  return "{\"found\":" + std::to_string(g_cams.size()) + ",\"searching\":" + (g_started && !g_done ? "true" : "false") + ",\"wide\":" +
         (g_wide ? "true" : "false") + (g_why.empty() ? std::string() : ",\"why\":\"" + g_why + "\"") + "}";
}

void ProbeCameras(LogFn log) {
  if (!g_done || !g_camVtable) return log("pov look probe: not ready");
  if (g_probe.joinable()) g_probe.join();
  g_probe = std::thread([log] {
    int n = 0;
    EachChunk([&](uintptr_t a, const uint8_t *b, size_t len) {
      for (size_t i = 0; i + 8 <= len && n < 8; i += 8) {
        if (At<uintptr_t>(b, i) != g_camVtable) continue;
        std::vector<uint8_t> o(0x500);
        if (!Copy(o.data(), a + i, o.size())) continue;
        uintptr_t meta = At<uintptr_t>(o.data(), CAM_META);
        uint32_t name = 0;
        Copy(&name, meta + NAME, 4);
        char line[1400];
        int k = snprintf(line, sizeof(line), "pov look probe: camera %llx meta %llx name %08x; +2a0:", static_cast<unsigned long long>(a + i),
                         static_cast<unsigned long long>(meta), name);
        for (size_t off = 0x2a0; off < 0x2d0; off += 4) k += snprintf(line + k, sizeof(line) - k, " %g", At<float>(o.data(), off));
        k += snprintf(line + k, sizeof(line) - k, "; +400:");
        for (size_t off = 0x400; off < 0x470; off += 4) k += snprintf(line + k, sizeof(line) - k, " %g", At<float>(o.data(), off));
        snprintf(line + k, sizeof(line) - k, "; flags +4f8: %02x %02x %02x", o[0x4f8], o[0x4f9], o[0x4fa]);
        log(line);
        n++;
      }
    });
    log("pov look probe: " + std::to_string(n) + " cameras");
  });
}

void Shutdown() {
  g_stop = true;
  if (g_scan.joinable()) g_scan.join();
  if (g_live.joinable()) g_live.join();
  if (g_probe.joinable()) g_probe.join();
  g_stop = false;
  if (g_done && g_wide) {
    for (const Cam &c : g_cams) Set(c, false);
    PatchLive();  // here, before the module goes
  }
}

}  // namespace povlook
