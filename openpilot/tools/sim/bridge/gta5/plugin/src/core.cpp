// The core (gta5op\core\gta5op_core_<build time>.dll): the openpilot camera, vehicle state and controls, run once per game
// frame by the loader.
#include <winsock2.h>
#include <windows.h>
#include <mmsystem.h>
#include <share.h>
#include <Xinput.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "capture.h"
#include "core_api.h"
#include "natives.h"
#include "net.h"
#include "ortho.h"
#include "povlook.h"
#include "present_hook.h"
#include "script_hook.h"

#pragma comment(lib, "xinput.lib")
#pragma comment(lib, "winmm.lib")

shv::Api shv::api;

namespace {

using namespace nat;

constexpr float PI = 3.14159265f;
constexpr float DEG = PI / 180.0f;

struct Config {
  std::string bridge;  // host:port; empty reads BRIDGE_FILE, which the bridge writes
  float vfov = 76.0f;
  bool lens = true;
  float mountHeight = 1.22f;   // above the ground, as the sim's calibration assumes
  float mountForward = NAN;    // from the vehicle origin; NAN = a quarter of the way to the front
  float curvGain = 3.4f;  // initial low-speed path curvature (1/m) per unit of steer bias, learned per car while driving
  float latKi = 1.0f;     // 1/s, integral on the yaw rate error, in units of the feed-forward
  // with no throttle the game slows a car hard, about -(coastAccel + coastPerSpeed * v); steertest with throttle=0 measures it
  float coastAccel = 3.11f;     // m/s^2
  float coastPerSpeed = 0.026f;  // m/s^2 per m/s
  // The game takes up a pedal only from a quarter of its travel (0.25, the same for every car), and there gives a lot at
  // once: a throttle under throttleEdge does nothing (the car coasts), at it gives about throttleEdgeDrive m/s^2 over
  // coasting, which about holds the speed. The brake likewise gives brakeEdgeGain beyond coasting at brakeEdge, and
  // goes on from there as steeply as if a brake of 1.0 gave brakeGain: the Model 3's is all on (11 m/s^2 beyond
  // coasting) by 0.4, a stock sedan's by 0.6 (brakeGain 23.5). What lies between nothing and an edge is given by
  // pulsing the pedal, at its edge for a share of the frames (pedalPulse: the frames a pulse lasts; 0: no pulsing, the
  // pedals as they were). Measured with steertest; the map driver sends each car's figures (lon).
  float brakeGain = 57.0f;
  float throttleEdge = 0.27f, throttleEdgeDrive = 3.4f;
  float brakeEdge = 0.26f, brakeEdgeGain = 0.75f;
  int pedalPulse = 1;
  float holdSpeed = 0.1f;   // m/s: a stop is held (the handbrake) once the car is this slow
  float reverseGain = 0.05f;  // backing up: pedal over its edge per m/s short of the speed asked (0.07 over is 1.5 m/s^2)
  bool brakeLights = true;  // the brake lights lit while the car is slowed or held, whichever pedal does it
  int keyEngage = VK_INSERT;  // F5-F8 are GTA's character switch
  int keyLeft = VK_LEFT;
  int keyRight = VK_RIGHT;
  int keySpeedUp = VK_UP;
  int keySpeedDown = VK_DOWN;
  int keyDebug = VK_DELETE;  // the map debug overlay: off, the route ahead alone, every layer, in turn
  int keyMark = VK_END;  // a bookmark: the bridge logs where and when, for review
  int keyRecord = VK_F9;  // the player's own drive recorded for the map, on and off
  int keyRules = VK_NEXT;  // Page Down: the map driver heeds stop signs and lights, or does not (Home freezes the game until Esc)
  int keyTraffic = VK_PRIOR;  // Page Up: the map driver's traffic mode (the game's traffic left on, and heeded), on or off
  int keyTest = VK_INSERT;  // Ctrl+Insert: a test press, counted for the map driver
  bool keyTestCtrl = true;  // the test key counts only with a Ctrl key held, and then not as the key alone
  int keyReport = VK_END;  // Ctrl+End: a behaviour report, counted for the map driver (End alone is the mark key)
  bool keyReportCtrl = true;
  int keyMode = VK_PRIOR;  // Ctrl+Page Up: the map driver's next driving mode (Page Up alone is the traffic key)
  bool keyModeCtrl = true;
  bool gpsRoute = false;   // our route on the game's minimap and map
  bool interleave = false;  // render the openpilot camera only on the frames it captures, the player's camera otherwise
  int interleaveLag = 0;    // game frames from a camera switch to the frame it renders in
  // > 0: the plugin holds the game to this many frames a second; a multiple of 20 puts openpilot frames a whole number of
  // game frames apart, where 90 FPS alternates 4 and 5 (44 and 56 ms), which the model sees as the speed jumping 11%
  float tickHz = 0;
  bool presentHook = true;  // when interleaving, take frames from the game's presents and keep them off screen
  // with the present hook, a render for each openpilot camera, at these vertical fields of view: about the road lens's
  // own pixel scale, and enough to fill the wide lens
  bool splitViews = false;
  float roadVfov = 30.0f, wideVfov = 116.0f;
  float wideDelay = 0.025f;  // s from the road view to the wide view; 0 is the next frame
  bool model3Chrome = false;  // the Model 3's trim: chrome, or its matte black chrome delete
  bool freeLook = true;       // the game's first-person camera in cars looks all the way round (povlook.cpp)
  bool handsFpAim = true;     // in first person, unarmed, aiming lets go of the whole hands pose (the gesture's hand is the left)
  bool sounds = true;         // the bridge's engage and disengage sounds
  float soundVolume = 0.5f;   // of their full scale
  bool lampFix = false;        // traffic light lamps drawn in the colour of the entrance they face (LampsStep)
};

#ifndef GTA5OP_BUILD
#define GTA5OP_BUILD "unstamped"  // build.ps1 gives the build time and its label
#endif

const char *BRIDGE_FILE = "C:\\Users\\Public\\gta5op-bridge.txt";

std::wstring g_dir;
Config g_cfg;
Link g_link;
Capture g_capture;
bool g_captureFailed = false;
enum class Hook { Off, On, Failed } g_hook = Hook::Off;
std::mutex g_logMutex;

std::mutex g_stateMutex;
std::string g_state = "{}";  // latest vehicle state as JSON, sent with each frame, or alone while there are none

// Whether to render and send openpilot's frames: the relay says ({"type": "frames", "on": 0|1}) as something takes them
// or not, and reads the state alone meanwhile. A bridge the plugin connects to directly never says, so the frames are
// on once a connection has gone FRAMES_GRACE s without the command.
constexpr double FRAMES_GRACE = 0.5;  // s
constexpr double STATE_EVERY = 0.05;  // s: the state alone at the frames' 20 Hz
int g_framesCmd = -1;  // this connection's frames command: -1 none yet, 0 off, 1 on
double g_connectedAt = 0;
bool g_frames = false;
std::atomic<double> g_lastFrameAt{0};
double g_nextState = 0;

std::atomic<int> g_engagePresses{0}, g_leftPresses{0}, g_rightPresses{0};
std::atomic<int> g_markPresses{0};  // a running count; the bridge logs each new one
std::atomic<int> g_rulesPresses{0};  // a running count; the map driver switches its stop handling at each new one
std::atomic<int> g_trafficPresses{0};  // likewise for its traffic mode
std::atomic<int> g_testPresses{0};  // a running count of the test key, for the map driver
std::atomic<int> g_reportPresses{0};  // likewise the report key: the map driver keeps a behaviour report at each new one
std::atomic<int> g_modePresses{0};  // likewise the mode key: the map driver takes its next driving mode at each new one
std::atomic<int> g_reportNotes{0};  // a running count of notes typed for those reports (the state's markNote with markFor "report")
std::atomic<int> g_leftCount{0}, g_rightCount{0};  // the arrow keys' running counts, for the bridge
// the bridge takes the arrow keys as its own (the map driver's prompts) and sets the indicator itself
std::atomic<bool> g_bridgeArrows{false};

// cruise speed buttons: a press, then repeats while held, as a car's stalk steps the set speed
struct HeldKey {
  int presses = 0, presses5 = 0;
  bool down = false;
  double nextRepeat = 0;
} g_speedUp, g_speedDown;

struct VehicleInfo {
  Vehicle handle = 0;
  Hash model = 0;
  std::string name;  // the model's display name
  float wheelBase = 2.7f;
  float midY = 0;  // the middle of the model's length, m forward of its origin
  float mountX = 0, mountY = 0, mountZ = 1.0f;  // the camera's position on the car, m right, forward and up of its origin
  float baseX = 0, baseY = 0, baseZ = 1.0f;     // the same before the mount's jitter
  std::string mountSource;  // how the base was found: bone, dims, ini (comma mount); probe, bones (dashcam)
  double dashcamAt = 0;     // when to find the dashcam mount: the car's collision isn't there on its first frames
  int wheelLf = -1;
} g_veh;

// Where the camera goes on each car. "comma" (the default): where a comma device mounts, low enough for openpilot's
// calibration; "dashcam": a dashcam's place for training data, high at the top centre of the windscreen, drop m below
// the roof and back m behind the glass. The jitter (m right, forward, up; deg pitch, yaw) is added to either.
struct Mount {
  std::string mode = "comma";
  float drop = 0.08f, back = 0.06f;
  float dx = 0, dy = 0, dz = 0, pitch = 0, yaw = 0;
} g_mount;

// held each frame while set; traffic off zeroes them all
struct Density {
  bool set = false;
  float vehicles = 1, random = 1, parked = 1, peds = 1, scenario = 1;
} g_density;

// what the world command last set, for the state (the clock's pause can't be read back)
struct World {
  std::string weather;
  float transition = 0, rain = -1;
  bool frozen = false;
} g_world;

// the shadows command's settings, for top-down shots where the sun's shadows hide road paint: the cascade shadow
// natives and a timecycle modifier, held each frame while set (scripts can reset them)
struct Shadows {
  bool set = false;
  float boundsScale = -1;  // CASCADE_SHADOWS_SET_CASCADE_BOUNDS_SCALE, < 0 left alone
  std::string sample;      // CASCADE_SHADOWS_SET_SHADOW_SAMPLE_TYPE, e.g. CSM_ST_SOFT16
  int aircraft = -1, dynamicDepth = -1, tracker = -1;
  float depthValue = -1;
  std::string timecycle;  // SET_TIMECYCLE_MODIFIER
  float strength = 1;
} g_shadows;

// palette indices to apply to a car, -1 to leave one
struct Colours {
  int primary = -1, secondary = -1, pearl = -1, wheel = -1;
  float dirt = -1;
};

// a car swap: the player's car replaced with a new one of a model, where it is and at its speed
struct Swap {
  int step = 0;  // 0 idle, 1 model loading
  Hash model = 0;
  Colours colours;
  double t = 0;
  int swaps = 0;
  std::string error;
} g_swap;

struct Motion {
  bool valid = false;
  float v = 0, aMeas = 0, yawRate = 0, heading = 0, pitch = 0, roll = 0;
  float grade = 0, bank = 0;  // radians: nose up, right side down
  bool allWheels = true;
  Vector3 pos{}, rotVel{}, steerBone{};
  int resets = 0;
  int collisions = 0;  // frames the car touched something, counted up so a 20 Hz reader misses none
  float bodyHealth = 0;
} g_m;

struct Driver {
  float steer = 0;  // left positive
  bool gas = false, brake = false;
} g_user;

struct Control {
  bool active = false;
  float curvature = 0, accel = 0;  // left-positive 1/m, m/s^2
  float reverse = 0;  // m/s to back up at, 0 driving forwards
  double t = -1e9;
  float latI = 0, lonI = 0;
  bool braking = false, wasLive = false, holding = false;
  int gear = 1;          // 1 forwards, -1 reverse: changed only once the car has stood a moment
  double restFrom = -1;  // since when the car has stood, or -1 while it moves
  bool tooFast = false;  // backing well over the speed asked for
  float pulse = 0;       // Pulse: the share of a frame's pedal owed so far
  bool pulseOn = false;
  int pulseLeft = 0;
  float steerOut = 0, throttleOut = 0, brakeOut = 0;
  float gradeF = 0;      // the grade through a filter, for the throttle's share against gravity
  float drive = 0;       // the throttle's drive (m/s^2 over coasting) last frame, which rises no faster than DRIVE_RISE
  double gripUntil = -1; // the throttle held back until then: a spinning wheel caught
  int gripCuts = 0;      // times that began, counted up so a 20 Hz reader misses none
  float revI = 0;        // backing up: reverse pedal added while the car is still short of the speed asked
  float revB = 0;        // backing too fast: braking (m/s^2) added while the car is still over the speed asked
  float climbUp = 0;     // up a steep climb: throttle let over the climb's ceiling while the car stood short of going
  float climbStood = 0;  // s the climb's ceiling has held the car short: standing, rolling back or losing speed
  bool climbCap = false; // the climb's ceiling held the throttle back last frame
} g_ctl;

// The path curvature per unit of steer bias. The game turns the wheels less the faster the car goes: steertest on the
// Model 3 gives this fraction of the low-speed gain, linear in the bias and the same at small lateral accelerations, so
// not tyre slip. The low-speed gain differs between cars with their steering lock and wheelbase, so it's learned while
// driving: a least-squares fit of the measured curvature against the bias applied a moment before, times the fraction,
// forgetting over several seconds. A single gain fitted at all speeds is off by 2x between a turn and a cruise.
constexpr float GAIN_SPEED[] = {0.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.5f, 16.5f, 20.0f, 24.0f, 29.0f, 35.0f};  // m/s
constexpr float GAIN_SHAPE[] = {1.0f, 0.985f, 0.87f, 0.745f, 0.65f, 0.553f, 0.465f, 0.388f, 0.338f, 0.285f, 0.25f};

float GainShape(float v) {
  constexpr int N = sizeof(GAIN_SPEED) / sizeof(GAIN_SPEED[0]);
  v = std::fabs(v);
  if (v >= GAIN_SPEED[N - 1]) return GAIN_SHAPE[N - 1];
  int i = 1;
  while (v > GAIN_SPEED[i]) i++;
  return GAIN_SHAPE[i - 1] + (GAIN_SHAPE[i] - GAIN_SHAPE[i - 1]) * (v - GAIN_SPEED[i - 1]) / (GAIN_SPEED[i] - GAIN_SPEED[i - 1]);
}

// curv_gain is the Model 3's; another vehicle starts from it scaled by wheelbase, as the curvature a wheel angle gives
// goes with 1/wheelbase. A start far off is never learned from: the fit takes a sample only near its prediction.
// A motorbike leans into a turn rather than steering as a car does: its own start, as measured on one (1.52 m)
constexpr float GAIN_WHEELBASE_M = 2.85f, GAIN_MAX = 12.0f, GAIN_BIKE = 2.3f;
struct CurvGain {
  bool schedule = true;  // false: one gain for all speeds, fitted above 5 m/s (the old way, for A/B tests)
  float low = 3.4f;  // at low speed with the schedule, at any speed without
  float seed = 3.4f;  // where low began for this vehicle: the fit's prior
  double num = 0, den = 0, nextLog = 0;
  int collisions = 0;
  double cleanFrom = 0;  // no fitting before then: a collision's yaw has nothing to do with the steering
  std::deque<std::pair<double, float>> applied;  // time, bias
  float At(float v) const { return schedule ? low * GainShape(v) : low; }
} g_curvGain;

void ResetCurvGain(bool schedule) {
  g_curvGain = CurvGain{};
  g_curvGain.schedule = schedule;
  g_curvGain.low = g_curvGain.seed = schedule ? g_cfg.curvGain : 1.55f;
}

double g_latLogUntil = 0;  // logs the steering loop each frame until then

// open-loop steering check: holds a steer bias and logs the motion it produces
struct SteerTest {
  double until = 0, nextLog = 0;
  float bias = 0, throttle = 0, brake = 0;
  float share = 1;  // of the frames the pedals are on (Pulse), 1: all
  int frames = 1;   // a pulse's length
} g_test;

Cam g_cam = 0;  // the openpilot camera for both views, also standing for the set while it exists
Cam g_cams[3] = {};  // by view: both, road, wide, each at its own field of view
int g_activeView = 0;
bool g_rendering = false;  // whether the game renders the script camera rather than its own
double g_nextOp = 0;       // when interleaving, the time of the next openpilot camera frame
uint64_t g_frameViews = 0;  // recent frames' camera, 4 bits each, newest lowest: 0 the player's, else the view plus one
double g_wideAt = -1;       // when to render the wide view that completes a road view, or -1
int g_ticks = 0, g_opCount = 0;
double g_drawSum = 0, g_drawMax = 0;  // s the map debug overlay took to draw, over the interleave stats period
double g_probeSum = 0;                // of which its ground probes
int g_debugPolys = 0;                 // its draw calls in the last frame
double g_statsT = 0;
float g_camPitch = 0, g_camYaw = 0;  // degrees, for checks against known rotations
int g_indicator = 0;  // 0 off, 1 left, 2 right
bool g_engaged = false;

// openpilot's set speed, from the bridge, for the speed readout
struct Hud {
  float setKph = 0, limitKph = 0;
  bool metric = false, engaged = false;
  std::string action, activity, rules, traffic;
  double t = -1e9;
} g_hud;

// A grab asked for with hud=0 or lines=0 (flag pictures): the HUD and the plugin's text, or the map's lines, flags and
// pins, are hidden from the tick it comes on, and the grab is asked of the present hook SHOT_TICKS ticks later, once frames
// drawn without them reach the screen; hidden until the grab has its frame or is given up
struct Shot {
  bool on = false, hud = false, lines = false, armed = false;  // hud, lines: hidden
  int ticks = 0, w = 0, q = 80;
  std::string path;
  double wait = 1.0, until = 0;
  bool quiet = false;
} g_shot;
constexpr int SHOT_TICKS = 3;

// the bridge's latest event text (an engage, a hand-back and why), below the set speed until it expires
struct HudEvent {
  std::string text;
  double until = 0;
} g_event;
constexpr double EVENT_FADE = 0.5;  // s it fades out over

struct Setup {
  int step = 0;  // 0 idle, 1 model loading, 2 waiting for the world to load, 3 placing on the road
  float x = 0, y = 0, z = 0, speed = 0;
  int minLanes = 0;  // lanes in the direction of travel, e.g. 3 for a freeway
  float heading = NAN;  // the direction wanted, deg
  int lane = -1;  // the lane wanted, from the left
  float laneX = NAN, laneY = NAN, laneZ = NAN, laneHeading = NAN;  // that lane's middle by the bridge's map: placed there as is
  Hash model = 0;
  double t = 0;
} g_setup;

// a test car placed ahead in the lane, whose true range the state reports for checking openpilot's lead estimate
struct Lead {
  Vehicle veh = 0;
  Ped driver = 0;
  Hash model = 0;
  float dist = 30, speed = 0, rearY = 0;  // rearY: the model's rear, from its origin
  bool loading = false;
  double t = 0;
} g_lead;
bool g_noTraffic = false;
double g_testGasUntil = 0;  // the gas command presses the pedal until then

// The AI expert driver: the player's ped drives its own car with a vehicle task, to a target the bridge keeps moving along
// the route (or the map's waypoint, or wandering), while openpilot's controls and the player's driving inputs are ignored.
struct Ai {
  bool on = false;
  bool hasTarget = false;
  Vector3 target{};
  float speed = 12.0f;     // m/s, the task's cruise speed and its cap
  int style = 1076369579;  // the story-mode taxi's: stops for cars, peds and lights, no short cuts
  float ability = 1.0f, aggressiveness = 0.0f;
  float stopRange = 5.0f, straightLine = 10.0f;
  std::string task = "longrange";  // or coord, wander
  std::string mode;                // what it drives to: target, waypoint, wander
  // what the game was given, re-tasked only when it changes: re-tasking makes the AI hesitate
  bool tasked = false, speedPending = false, stylePending = false;
  std::string taskedKey;
  Vector3 taskedTarget{}, waypoint{};
  double taskedAt = -1e9, waypointAt = -1e9;
  int status = 7, retasks = 0, aborts = 0;
  std::string error;
} g_ai;
std::atomic<bool> g_aiOn{false};
std::atomic<int> g_aiAbortPresses{0};  // the engage key while the AI drives
bool LeadTruth(float &ahead, float &left, float &speed);
std::string SpawnState();
float CameraHeight(double now);
float VehicleAhead(double now);
std::string AiState(Vehicle v);

void Log(const std::string &msg) {
  std::lock_guard lk(g_logMutex);
  WriteLog(g_dir, "core", msg);
}

// This core's file name, as the loader found it in gta5op\core.
std::string CoreFile() {
  HMODULE self = nullptr;
  wchar_t path[MAX_PATH] = L"";
  if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         reinterpret_cast<LPCWSTR>(&CoreFile), &self))
    GetModuleFileNameW(self, path, MAX_PATH);
  return std::filesystem::path(path).filename().string();
}

// "plugin":{core (the running core's file), build (its build time and label), log (this run's log, in gta5op\logs)}
std::string PluginState() {
  static const std::string s = "\"plugin\":{\"core\":\"" + CoreFile() + "\",\"build\":\"" GTA5OP_BUILD "\",\"log\":\"" +
                               std::filesystem::path(LogName()).string() + "\"}";
  return s;
}

std::string IniPath() { return std::filesystem::path(g_dir + L"\\gta5op.ini").string(); }

void ReadConfig() {
  std::string ini = IniPath();
  auto str = [&](const char *key, const std::string &def) {
    char buf[256];
    GetPrivateProfileStringA("gta5op", key, def.c_str(), buf, sizeof(buf), ini.c_str());
    return std::string(buf);
  };
  auto num = [&](const char *key, float def) {
    std::string s = str(key, "");
    return s.empty() ? def : static_cast<float>(atof(s.c_str()));
  };
  auto key = [&](const char *k, int def) {
    std::string s = str(k, "");
    return s.empty() ? def : static_cast<int>(strtol(s.c_str(), nullptr, 0));
  };
  Config c;
  c.bridge = str("bridge", "");
  c.vfov = num("vfov", c.vfov);
  c.lens = num("lens", 1) != 0;
  c.mountHeight = num("mount_height", c.mountHeight);
  c.mountForward = num("mount_forward", NAN);
  c.curvGain = num("curv_gain", c.curvGain);
  c.latKi = num("lat_ki", c.latKi);
  c.coastAccel = num("coast_accel", c.coastAccel);
  c.coastPerSpeed = num("coast_per_speed", c.coastPerSpeed);
  // (under 20: an ini from when this was what full brake was taken to give, 8)
  if (num("brake_gain", c.brakeGain) >= 20) c.brakeGain = num("brake_gain", c.brakeGain);
  c.throttleEdge = num("throttle_edge", c.throttleEdge);
  c.throttleEdgeDrive = num("throttle_edge_drive", c.throttleEdgeDrive);
  c.brakeEdge = num("brake_edge", c.brakeEdge);
  c.brakeEdgeGain = num("brake_edge_gain", c.brakeEdgeGain);
  c.pedalPulse = static_cast<int>(num("pedal_pulse", static_cast<float>(c.pedalPulse)));
  c.holdSpeed = num("hold_speed", c.holdSpeed);
  c.reverseGain = num("reverse_gain", c.reverseGain);
  c.brakeLights = num("brake_lights", c.brakeLights ? 1.0f : 0.0f) != 0;
  c.keyEngage = key("key_engage", c.keyEngage);
  c.keyLeft = key("key_left", c.keyLeft);
  c.keyRight = key("key_right", c.keyRight);
  c.keySpeedUp = key("key_speed_up", c.keySpeedUp);
  c.keySpeedDown = key("key_speed_down", c.keySpeedDown);
  c.keyDebug = key("key_debug", c.keyDebug);
  c.keyMark = key("key_mark", c.keyMark);
  c.keyRecord = key("key_record", c.keyRecord);
  c.keyRules = key("key_rules", c.keyRules);
  c.keyTraffic = key("key_traffic", c.keyTraffic);
  std::string test = str("key_test", "");  // a code, or ctrl+ and a code
  if (!test.empty()) {
    c.keyTestCtrl = _strnicmp(test.c_str(), "ctrl+", 5) == 0;
    c.keyTest = static_cast<int>(strtol(test.c_str() + (c.keyTestCtrl ? 5 : 0), nullptr, 0));
  }
  std::string report = str("key_report", "");  // likewise
  if (!report.empty()) {
    c.keyReportCtrl = _strnicmp(report.c_str(), "ctrl+", 5) == 0;
    c.keyReport = static_cast<int>(strtol(report.c_str() + (c.keyReportCtrl ? 5 : 0), nullptr, 0));
  }
  std::string mode = str("key_mode", "");  // likewise
  if (!mode.empty()) {
    c.keyModeCtrl = _strnicmp(mode.c_str(), "ctrl+", 5) == 0;
    c.keyMode = static_cast<int>(strtol(mode.c_str() + (c.keyModeCtrl ? 5 : 0), nullptr, 0));
  }
  c.gpsRoute = num("gps_route", 0) != 0;
  c.interleave = num("interleave", 0) != 0;
  c.interleaveLag = std::clamp(key("interleave_lag", 0), 0, 8);
  c.tickHz = std::clamp(num("tick_hz", 0), 0.0f, 240.0f);
  c.presentHook = num("present_hook", 1) != 0;
  c.splitViews = num("split_views", 0) != 0;
  c.model3Chrome = num("model3_chrome", 0) != 0;
  c.freeLook = num("free_look", 1) != 0;
  c.handsFpAim = num("hands_fp_aim", 1) != 0;
  c.sounds = num("sounds", 1) != 0;
  c.soundVolume = std::clamp(num("sound_volume", c.soundVolume), 0.0f, 1.0f);
  c.lampFix = num("lamp_fix", 0) != 0;
  c.roadVfov = num("road_vfov", c.roadVfov);
  c.wideVfov = num("wide_vfov", c.wideVfov);
  g_cfg = c;
}

std::string BridgeAddress() {
  if (!g_cfg.bridge.empty()) return g_cfg.bridge;
  std::ifstream f(BRIDGE_FILE);
  std::string addr;
  std::getline(f, addr);
  while (!addr.empty() && isspace(static_cast<unsigned char>(addr.back()))) addr.pop_back();
  return addr;
}

HWND FindGameWindow() {
  struct Search {
    DWORD pid;
    HWND best;
    long area;
  } s{GetCurrentProcessId(), nullptr, 0};
  EnumWindows([](HWND h, LPARAM p) -> BOOL {
    auto *s = reinterpret_cast<Search *>(p);
    DWORD pid = 0;
    GetWindowThreadProcessId(h, &pid);
    RECT r;
    if (pid == s->pid && IsWindowVisible(h) && GetClientRect(h, &r)) {
      long area = (r.right - r.left) * (r.bottom - r.top);
      if (area > s->area) {
        s->best = h;
        s->area = area;
      }
    }
    return TRUE;
  }, reinterpret_cast<LPARAM>(&s));
  return s.best;
}

std::string Num(double v) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%.6g", std::isfinite(v) ? v : 0.0);
  return buf;
}

std::string Vec(const Vector3 &v) { return "[" + Num(v.x) + "," + Num(v.y) + "," + Num(v.z) + "]"; }

float WrapDeg(float d) {
  while (d > 180) d -= 360;
  while (d < -180) d += 360;
  return d;
}

// *** camera ***

void AttachCamera() {
  for (Cam c : g_cams)
    HARD_ATTACH_CAM_TO_ENTITY(c, g_veh.handle, g_camPitch + g_mount.pitch, 0.0f, g_camYaw + g_mount.yaw, g_veh.mountX, g_veh.mountY, g_veh.mountZ, TRUE);
}

// the mount from its base and jitter, onto the camera
void ApplyMount() {
  g_veh.mountX = g_veh.baseX + g_mount.dx;
  g_veh.mountY = g_veh.baseY + g_mount.dy;
  g_veh.mountZ = g_veh.baseZ + g_mount.dz;
  if (g_cam) AttachCamera();
}

// A camera per view rather than one whose field of view changes: the game can apply a new field of view a frame late,
// even one set frames ahead, while switching the active camera takes effect on the frame.
void ActivateCamera() {
  const float fovs[3] = {g_cfg.vfov, g_cfg.roadVfov, g_cfg.wideVfov};
  for (int i = 0; i < 3; i++) {
    g_cams[i] = CREATE_CAM("DEFAULT_SCRIPTED_CAMERA", FALSE);
    SET_CAM_FOV(g_cams[i], fovs[i]);
    SET_CAM_NEAR_CLIP(g_cams[i], 0.05f);
  }
  g_cam = g_cams[HOOK_BOTH];
  AttachCamera();
  SET_CAM_ACTIVE(g_cam, TRUE);
  g_activeView = HOOK_BOTH;
  g_rendering = false;
  g_frameViews = 0;
  g_wideAt = -1;
  Log(std::string("camera on") + (g_cfg.interleave ? ", interleaved" : ""));
}

// the radar's top-right corner on screen, from where frontend.xml puts it (left-bottom aligned at -0.0045, 0.002, 0.150 x
// 0.188888), with a margin for its frame and shadow
void RadarCorner(float &right, float &top) {
  SET_SCRIPT_GFX_ALIGN('L', 'B');
  GET_SCRIPT_GFX_ALIGN_POSITION(-0.0045f + 0.150f + 0.015f, 0.002f - 0.188888f - 0.02f, &right, &top);
  RESET_SCRIPT_GFX_ALIGN();
}

void RenderCamera(bool on) {
  if (on != g_rendering) RENDER_SCRIPT_CAMS(on, FALSE, 0, TRUE, FALSE, 0);
  g_rendering = on;
}

// A camera looking straight down on a point (topcam command), shown on the player's frames instead of the gameplay
// camera, to check the map overlay against the road paint from above; openpilot's frames are unchanged. Its pitch
// (degrees, -90 straight down) can be raised to look across at the car, as at its lamps from in front or behind
struct TopCam {
  bool on = false, follow = true, hud = true;
  float x = 0, y = 0, height = 40, heading = 0, fov = 50, pitch = -90;
  float ground = 0;    // the game's ground under the point, which the height is above
  float dof = -1;      // depth of field strength (0 none), -1 the camera's own
  float lod = 0;       // the game's LOD distance scale while it's on, 0 the game's own
  float zref = NAN;    // a height near that ground (the road's, from the map), else the vehicle's
  bool abs = false;    // the height is above zref itself, unprobed: under a bridge, where the probe finds its deck
  bool focus = false;  // the game streams the world around the point, not the player
  bool top = false;    // the height is above the highest surface over tw x th m around the point (roofs, decks, treetops),
                       // probed from far above at 5x5 points; low is the lowest of them
  float tw = 0, th = 0, low = 0;
  bool shown = false;  // the active camera
  Cam cam = 0;
} g_top;

// Picks the frames to render the openpilot camera in, and returns the view the frame being drawn shows (a HOOK_ view), or
// -1 for the player's camera. Interleaved, that's one frame at each 20 Hz capture time, or with split views a road view
// then a wide view half a period later, so the player's frames are evenly spaced; the rest are the player's camera.
// holds the game's frame loop to tick_hz while the frames are on: waits in the script tick until the next frame's slot
void PaceTick() {
  static double next = 0;
  if (g_cfg.tickHz <= 0 || !g_frames) {
    next = 0;
    return;
  }
  double period = 1.0 / g_cfg.tickHz, now = QpcSeconds();
  if (next == 0 || now > next + period) next = now;  // late: start over rather than rush frames to catch up
  while ((now = QpcSeconds()) < next) {
    if (next - now > 0.003) Sleep(1);
    else YieldProcessor();
  }
  next += period;
}

int UpdateCameraFrame(double now, float dt, bool split) {
  int view = HOOK_BOTH;
  if (g_cfg.interleave) {
    double t = now + 0.5 * dt;
    bool op = t >= g_nextOp;
    static int sincePaced = 0;
    int every = static_cast<int>(std::lround(0.05 * g_cfg.tickHz));
    if (g_cfg.tickHz > 0 && every >= 2) op = ++sincePaced >= every;  // paced: every so many frames, the same game time apart
    if (op) sincePaced = 0;
    // game time between openpilot frames, which is what the model sees the world move by
    static int sinceTicks = 0, gapTicks[10] = {};
    static double sinceGame = 0, gapSum = 0, gapSq = 0, gapMax = 0;
    sinceTicks++, sinceGame += dt;
    if (op) {
      gapTicks[std::min(sinceTicks, 9)]++;
      gapSum += sinceGame, gapSq += sinceGame * sinceGame, gapMax = std::max(gapMax, sinceGame);
      sinceTicks = 0, sinceGame = 0;
    }
    if (op) {
      view = split ? HOOK_ROAD : HOOK_BOTH;
      if (split) g_wideAt = t + g_cfg.wideDelay;
      g_nextOp = std::max(g_nextOp + 0.05, t);
    } else if (g_wideAt > 0 && t >= g_wideAt) {
      view = HOOK_WIDE;
      g_wideAt = -1;
    } else {
      view = -1;
    }
    g_ticks++;
    g_opCount += view >= 0;
    if (now - g_statsT > 10) {
      int n = 0;
      std::string hist;
      for (int i = 1; i < 10; i++) n += gapTicks[i], hist += gapTicks[i] ? " " + std::to_string(i) + ":" + std::to_string(gapTicks[i]) : "";
      double mean = gapSum / std::max(n, 1), sd = std::sqrt(std::max(0.0, gapSq / std::max(n, 1) - mean * mean));
      if (g_statsT)
        Log("interleave: " + std::to_string(g_ticks) + " ticks, " + std::to_string(g_opCount) + " openpilot frames in 10 s, ticks apart" + hist +
            ", game ms apart mean " + Num(1000 * mean) + " sd " + Num(1000 * sd) + " max " + Num(1000 * gapMax) +
            (g_drawSum > 0 ? ", overlay draw ms per tick mean " + Num(1000 * g_drawSum / std::max(g_ticks, 1)) + " max " + Num(1000 * g_drawMax) +
                                 " (ground probes mean " + Num(1000 * g_probeSum / std::max(g_ticks, 1)) + "), " + std::to_string(g_debugPolys) + " polys"
                           : std::string()));
      g_drawSum = g_drawMax = g_probeSum = 0;
      std::fill(std::begin(gapTicks), std::end(gapTicks), 0);
      gapSum = gapSq = gapMax = 0;
      g_ticks = g_opCount = 0;
      g_statsT = now;
    }
  }
  if (view >= 0 && (view != g_activeView || g_top.shown)) {
    if (g_top.shown) SET_CAM_ACTIVE(g_top.cam, FALSE), g_top.shown = false;
    SET_CAM_ACTIVE(g_cams[g_activeView], FALSE);
    SET_CAM_ACTIVE(g_cams[view], TRUE);
    g_activeView = view;
  } else if (view < 0 && g_top.cam && !g_top.shown) {
    SET_CAM_ACTIVE(g_cams[g_activeView], FALSE);
    SET_CAM_ACTIVE(g_top.cam, TRUE);
    g_top.shown = true;
  }
  RenderCamera(view >= 0 || g_top.cam != 0);
  g_frameViews = (g_frameViews << 4) | uint64_t(view + 1);
  return int((g_frameViews >> (4 * g_cfg.interleaveLag)) & 0xF) - 1;
}

void ReleaseTopCam() {
  if (!g_top.cam) return;
  if (g_top.shown) SET_CAM_ACTIVE(g_top.cam, FALSE);
  if (!g_cam) RENDER_SCRIPT_CAMS(FALSE, FALSE, 0, TRUE, FALSE, 0), g_rendering = false;
  else if (g_top.shown) SET_CAM_ACTIVE(g_cams[g_activeView], TRUE);
  if (DOES_CAM_EXIST(g_top.cam)) DESTROY_CAM(g_top.cam, FALSE);
  g_top.cam = 0, g_top.shown = false;
  if (g_top.focus) CLEAR_FOCUS(), g_top.focus = false;
}

// places the top camera over the vehicle (follow) or the given point; without the openpilot camera it's shown here
// the highest and lowest surfaces over the top camera's area (TopCam::top), false while the game has no collision there
bool TopSurface(float &high) {
  high = -1e9f;
  float low = 1e9f;
  for (int a = -2; a <= 2; a++)
    for (int b = -2; b <= 2; b++) {
      float x = g_top.x + a * 0.25f * g_top.tw, y = g_top.y + b * 0.25f * g_top.th, z = 0;
      if (!GET_GROUND_Z_FOR_3D_COORD(x, y, 1500.0f, &z, FALSE, FALSE)) continue;
      high = std::max(high, z), low = std::min(low, z);
    }
  if (high < -1e8f) return false;
  g_top.low = low;
  return true;
}

void UpdateTopCam(Entity follow) {
  if (!g_top.on) return ReleaseTopCam();
  if (!g_top.cam) {
    g_top.cam = CREATE_CAM("DEFAULT_SCRIPTED_CAMERA", FALSE);
    SET_CAM_NEAR_CLIP(g_top.cam, 0.5f);
  }
  Vector3 ref = GET_ENTITY_COORDS(follow ? follow : PLAYER_PED_ID(), TRUE);
  if (g_top.follow) g_top.x = ref.x, g_top.y = ref.y;
  float z = 0, probe = std::isnan(g_top.zref) ? ref.z : g_top.zref;
  if (g_top.abs && !std::isnan(g_top.zref)) g_top.ground = g_top.zref;
  else if (g_top.top && TopSurface(z))
    g_top.ground = z;
  else
    g_top.ground = GET_GROUND_Z_FOR_3D_COORD(g_top.x, g_top.y, probe + 10.0f, &z, FALSE, FALSE) && std::fabs(z - probe) < 15.0f
                       ? z
                       : (std::isnan(g_top.zref) ? ref.z - 0.5f : g_top.zref);
  SET_CAM_FOV(g_top.cam, g_top.fov);
  if (g_top.dof >= 0) SET_CAM_USE_SHALLOW_DOF_MODE(g_top.cam, FALSE), SET_CAM_DOF_STRENGTH(g_top.cam, g_top.dof);
  SET_CAM_MOTION_BLUR_STRENGTH(g_top.cam, 0.0f);
  // lod < 0: the game's LOD distances scaled by how far the lowest ground is below the camera, over the height, so the
  // ground keeps the detail it has from `height` up (a camera over a tower is far above the street)
  float lod = g_top.lod < 0 && g_top.top ? std::clamp((g_top.ground - g_top.low + g_top.height) / g_top.height, 1.0f, 10.0f) : g_top.lod;
  if (lod > 0) OVERRIDE_LODSCALE_THIS_FRAME(lod);
  SET_CAM_COORD(g_top.cam, g_top.x, g_top.y, g_top.ground + g_top.height);
  SET_CAM_ROT(g_top.cam, g_top.pitch, 0.0f, g_top.heading, 2);
  bool away = std::hypot(g_top.x - ref.x, g_top.y - ref.y) > 60.0f;
  if (away) SET_FOCUS_POS_AND_VEL(g_top.x, g_top.y, g_top.ground, 0, 0, 0), g_top.focus = true;
  else if (g_top.focus) CLEAR_FOCUS(), g_top.focus = false;
  if (!g_cam && !g_top.shown) {
    SET_CAM_ACTIVE(g_top.cam, TRUE);
    RENDER_SCRIPT_CAMS(TRUE, FALSE, 0, TRUE, FALSE, 0);
    g_rendering = true, g_top.shown = true;
  }
}

// Test pins for the top camera's projection (pins command): at each point on the game's ground, a vertical magenta
// line `height` m tall and a green cross 1.2 m wide, drawn on the player's frames. Seen straight down, an orthographic
// render shows each line as a dot at the cross's centre.
struct Pin {
  float x, y, z;
};
std::vector<Pin> g_pins;
float g_pinHeight = 30.0f;

void DrawPins() {
  for (Pin &p : g_pins) {
    if (std::isnan(p.z)) {
      float z = 0;
      if (!GET_GROUND_Z_FOR_3D_COORD(p.x, p.y, 1000.0f, &z, FALSE, FALSE)) continue;
      p.z = z;
      Log("pin " + Num(p.x) + "," + Num(p.y) + " on the ground at " + Num(z));
    }
    float z = p.z + 0.05f;
    DRAW_LINE(p.x, p.y, z, p.x, p.y, z + g_pinHeight, 255, 0, 255, 255);
    DRAW_LINE(p.x - 0.6f, p.y, z, p.x + 0.6f, p.y, z, 0, 255, 0, 255);
    DRAW_LINE(p.x, p.y - 0.6f, z, p.x, p.y + 0.6f, z, 0, 255, 0, 255);
  }
}

std::string PinsState() {
  std::string s = "\"pins\":[";
  for (size_t i = 0; i < g_pins.size(); i++) s += std::string(i ? "," : "") + "[" + Num(g_pins[i].x) + "," + Num(g_pins[i].y) + "," + Num(g_pins[i].z) + "]";
  return s + "]";
}

std::string TopCamState() {
  return "\"topcam\":{\"on\":" + std::string(g_top.on ? "true" : "false") + ",\"x\":" + Num(g_top.x) + ",\"y\":" + Num(g_top.y) +
         ",\"ground\":" + Num(g_top.ground) + ",\"height\":" + Num(g_top.height) + ",\"heading\":" + Num(g_top.heading) +
         ",\"fov\":" + Num(g_top.fov) + ",\"abs\":" + (g_top.abs ? "true" : "false") +
         ",\"low\":" + Num(g_top.low) + ",\"lod\":" + Num(g_top.lod) + "}";
}

void ReleaseCamera() {
  if (!g_cam) return;
  if (g_top.shown) SET_CAM_ACTIVE(g_top.cam, FALSE), g_top.shown = false;
  RENDER_SCRIPT_CAMS(FALSE, FALSE, 0, TRUE, FALSE, 0);
  g_rendering = false;
  for (Cam &c : g_cams) {
    if (c && DOES_CAM_EXIST(c)) DESTROY_CAM(c, FALSE);
    c = 0;
  }
  g_cam = 0;
  Log("camera off");
}

// *** vehicle ***

std::string HashKey(Hash h) {
  char key[16];
  snprintf(key, sizeof(key), "0x%08X", h);
  return key;
}

std::string ModelKey(Vehicle v) { return HashKey(GET_ENTITY_MODEL(v)); }

void ReleaseControls() {
  if (g_veh.handle && DOES_ENTITY_EXIST(g_veh.handle)) {
    if (g_ctl.holding) SET_VEHICLE_HANDBRAKE(g_veh.handle, FALSE);
    if (g_ctl.braking) SET_VEHICLE_BRAKE_LIGHTS(g_veh.handle, FALSE);
    SET_VEHICLE_INDICATOR_LIGHTS(g_veh.handle, 0, FALSE);
    SET_VEHICLE_INDICATOR_LIGHTS(g_veh.handle, 1, FALSE);
  }
  g_ctl.holding = g_ctl.braking = g_ctl.tooFast = false;
  g_ctl.gear = 1;
  g_ctl.restFrom = -1;
}

// A comma device's place: behind the windscreen, from the car's windscreen bone, else a quarter of the way to its front
void CommaMount() {
  Vehicle v = g_veh.handle;
  Vector3 mn{}, mx{};
  GET_MODEL_DIMENSIONS(g_veh.model, &mn, &mx);
  g_veh.baseX = 0;
  g_veh.baseY = std::isnan(g_cfg.mountForward) ? 0.25f * mx.y : g_cfg.mountForward;
  g_veh.baseZ = mn.z + g_cfg.mountHeight;
  g_veh.mountSource = "dims";
  // behind the windscreen, as a comma device is mounted, whatever the cabin's height; the bone sits low on the glass
  int ws = GET_ENTITY_BONE_INDEX_BY_NAME(v, "windscreen");
  if (ws >= 0 && std::isnan(g_cfg.mountForward)) {
    Vector3 w = GET_WORLD_POSITION_OF_ENTITY_BONE(v, ws);
    Vector3 l = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(v, w.x, w.y, w.z);
    g_veh.baseY = l.y;
    // and at least as high as a comma device sits below the roof (a Model 3 calibrates to 1.20-1.23 m, 0.29 m below
    // its roof): the driving model judges scale from the camera's height, reading speeds 20% fast from 9 cm too low
    g_veh.baseZ = std::max(l.z + 0.08f, mx.z - 0.29f);
    g_veh.mountSource = "bone";
  }
  // a mount set with the camera command for this model
  char saved[32];
  GetPrivateProfileStringA("mount_forward", ModelKey(v).c_str(), "", saved, sizeof(saved), IniPath().c_str());
  if (saved[0]) {
    g_veh.baseY = static_cast<float>(atof(saved));
    g_veh.mountSource = "ini";
  }
}

// a bone's position in the car's own axes
bool BoneLocal(Vehicle v, const char *bone, Vector3 &out) {
  int i = GET_ENTITY_BONE_INDEX_BY_NAME(v, bone);
  if (i < 0) return false;
  Vector3 w = GET_WORLD_POSITION_OF_ENTITY_BONE(v, i);
  out = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(v, w.x, w.y, w.z);
  return true;
}

// the top of the car's own body straight down through a point (its axes), from a probe of its collision
bool SurfaceZ(Vehicle v, float x, float y, float top, float bottom, float &z) {
  Vector3 a = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(v, x, y, top), b = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(v, x, y, bottom);
  int test = START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE(a.x, a.y, a.z, b.x, b.y, b.z, 2, 0, 7);
  BOOL hit = FALSE;
  Vector3 end{}, normal{};
  Entity e = 0;
  if (GET_SHAPE_TEST_RESULT(test, &hit, &end, &normal, &e) != 2 || !hit || (e && e != v)) return false;
  z = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(v, end.x, end.y, end.z).z;
  return true;
}

// A dashcam's place, at the top centre of the windscreen: probes down the car's centre line give the roof's height over
// the driver and where the windscreen falls through drop below it; the camera goes back behind the glass there. Without
// them, the windscreen bone and the model's top stand in, the glass taken as rising 1.2 m back per m up. A result
// outside the cabin keeps the comma mount.
void DashcamMount() {
  Vehicle v = g_veh.handle;
  Vector3 mn{}, mx{}, seat{}, ws{};
  GET_MODEL_DIMENSIONS(g_veh.model, &mn, &mx);
  bool hasSeat = BoneLocal(v, "seat_dside_f", seat), hasWs = BoneLocal(v, "windscreen", ws);
  float seatY = hasSeat ? seat.y : 0.0f;
  constexpr float STEP = 0.05f;
  float y0 = seatY - 0.4f, y1 = hasWs ? ws.y + 0.8f : 0.7f * mx.y;
  std::vector<float> zs;
  for (float y = y0; y <= y1 && zs.size() < 120; y += STEP) {
    float z = NAN;
    zs.push_back(SurfaceZ(v, 0.0f, y, mx.z + 0.5f, mn.z + 0.3f, z) ? z : NAN);
  }
  int hits = 0;
  float roof = -1e9f;
  for (size_t i = 0; i < zs.size(); i++) {
    hits += !std::isnan(zs[i]);
    if (y0 + i * STEP <= seatY + 0.3f && !std::isnan(zs[i])) roof = std::max(roof, zs[i]);
  }
  bool roofOk = roof > mn.z + 0.9f && roof < mx.z + 0.05f;
  float camY = NAN, camZ = NAN;
  std::string source;
  if (roofOk) {
    camZ = roof - g_mount.drop;
    // forward from over the driver to where the glass falls through the camera's height
    for (size_t i = 1; i < zs.size(); i++) {
      float y = y0 + i * STEP, a = zs[i - 1], b = zs[i];
      if (y - STEP < seatY || std::isnan(a) || std::isnan(b) || !(a > camZ && b <= camZ)) continue;
      camY = y - STEP + STEP * (a - camZ) / (a - b) - g_mount.back;
      source = "probe";
      break;
    }
  }
  if (source.empty() && hasWs) {
    camZ = (roofOk ? roof : mx.z - 0.03f) - g_mount.drop;
    camY = ws.y - 1.2f * std::max(0.0f, camZ - ws.z) - g_mount.back;
    source = "bones";
  }
  if (hasSeat && camY < seatY + 0.3f) camY = seatY + 0.3f;  // ahead of the driver's head
  bool ok = !source.empty() && camZ > mn.z + 0.8f && camZ < mx.z && camY > mn.y && camY < mx.y;
  Log("dashcam mount: " + (ok ? source : "none, comma mount kept") + ", " + std::to_string(hits) + "/" + std::to_string(zs.size()) +
      " probes hit, roof " + (roofOk ? Num(roof) : "?") + ", seat " + (hasSeat ? Num(seat.y) : "?") + ", windscreen " +
      (hasWs ? Vec(ws) : "?") + " -> " + Num(camY) + " fwd, " + Num(camZ) + " up");
  if (!ok) return;
  g_veh.baseX = 0;
  g_veh.baseY = camY;
  g_veh.baseZ = camZ;
  g_veh.mountSource = source;
  ApplyMount();
}

// The Model 3's matte black chrome delete is its mod kit's one roof-slot part, as Los Santos Customs sells it. Set only on
// cars the plugin spawns or is told to, so one the player customised keeps its choice.
const int MODEL3_TRIM_SLOT = 10;
void SetModel3Trim(Vehicle v, bool chrome) {
  if (GET_ENTITY_MODEL(v) != GET_HASH_KEY("tmodel")) return;
  SET_VEHICLE_MOD_KIT(v, 0);
  if (GET_NUM_VEHICLE_MODS(v, MODEL3_TRIM_SLOT) < 1) {
    Log("model 3 trim: the car has no chrome delete part (an older build of the add-on)");
    return;
  }
  if (chrome) REMOVE_VEHICLE_MOD(v, MODEL3_TRIM_SLOT);
  else SET_VEHICLE_MOD(v, MODEL3_TRIM_SLOT, 0, FALSE);
}

// The Model 3's interior: its white leather takes the trim paint layer's colour (extra colour 5), and the kit's chassis-slot
// part swaps it for a black copy, as Los Santos Customs sells it; matte black (12) uses that part where the car has it.
const int MODEL3_INTERIOR_SLOT = 5;
const int MATTE_BLACK = 12;
void SetInterior(Vehicle v, int colour) {
  bool part = false;
  if (GET_ENTITY_MODEL(v) == GET_HASH_KEY("tmodel")) {
    SET_VEHICLE_MOD_KIT(v, 0);
    part = GET_NUM_VEHICLE_MODS(v, MODEL3_INTERIOR_SLOT) > 0;
  }
  if (part && colour == MATTE_BLACK) {
    SET_VEHICLE_MOD(v, MODEL3_INTERIOR_SLOT, 0, FALSE);
    return;
  }
  if (part) REMOVE_VEHICLE_MOD(v, MODEL3_INTERIOR_SLOT);
  SET_VEHICLE_EXTRA_COLOUR_5(v, colour);
}

void OnVehicleChanged(Vehicle v) {
  ReleaseControls();
  ReleaseCamera();
  g_veh = VehicleInfo{};
  g_veh.handle = v;
  ResetCurvGain(g_curvGain.schedule);
  int resets = g_m.resets;
  g_m = Motion{};
  g_m.resets = resets + 1;
  g_indicator = 0;
  if (!v) return;
  SET_VEHICLE_RADIO_ENABLED(v, FALSE);
  g_veh.model = GET_ENTITY_MODEL(v);
  for (const char *c = GET_DISPLAY_NAME_FROM_VEHICLE_MODEL(g_veh.model); c && *c; c++)
    if (isalnum(static_cast<unsigned char>(*c)) || *c == '_' || *c == ' ') g_veh.name += *c;
  Vector3 mn{}, mx{};
  GET_MODEL_DIMENSIONS(g_veh.model, &mn, &mx);
  g_veh.midY = (mn.y + mx.y) / 2;
  CommaMount();
  ApplyMount();
  if (g_mount.mode == "dashcam") g_veh.dashcamAt = QpcSeconds() + 0.3;
  int lf = GET_ENTITY_BONE_INDEX_BY_NAME(v, "wheel_lf"), lr = GET_ENTITY_BONE_INDEX_BY_NAME(v, "wheel_lr");
  g_veh.wheelLf = lf;
  if (lf >= 0 && lr >= 0) {
    Vector3 a = GET_WORLD_POSITION_OF_ENTITY_BONE(v, lf), b = GET_WORLD_POSITION_OF_ENTITY_BONE(v, lr);
    Vector3 la = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(v, a.x, a.y, a.z), lb = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(v, b.x, b.y, b.z);
    float wb = la.y - lb.y;
    if (wb > 1.0f && wb < 8.0f) g_veh.wheelBase = wb;
    if (wb > 1.0f && wb < 8.0f && g_curvGain.schedule)
      g_curvGain.low = g_curvGain.seed = IS_THIS_MODEL_A_BIKE(g_veh.model) ? GAIN_BIKE : std::clamp(g_cfg.curvGain * GAIN_WHEELBASE_M / wb, 1.0f, GAIN_MAX);
  }
  Log("vehicle " + std::to_string(v) + ": wheelbase " + Num(g_veh.wheelBase) + " m, mount " + Num(g_veh.mountY) + " fwd, " +
      Num(g_veh.mountZ) + " up (model z " + Num(mn.z) + ".." + Num(mx.z) + "), steering gain from " + Num(g_curvGain.low));
}

bool GameFocused() {
  DWORD pid = 0;
  GetWindowThreadProcessId(GetForegroundWindow(), &pid);
  return pid == GetCurrentProcessId();
}

// the driver's own inputs, read from the devices: the game's control values include what the plugin injects
void PollHeldKey(HeldKey &k, int vk, bool focused, double now) {
  bool down = focused && (GetAsyncKeyState(vk) & 0x8000) != 0;
  // with shift, a step to the next multiple of 5, as a car's stalk pushed past its detent
  int &presses = (GetAsyncKeyState(VK_SHIFT) & 0x8000) ? k.presses5 : k.presses;
  if (down && !k.down) {
    presses++;
    k.nextRepeat = now + 0.5;
  } else if (down && now >= k.nextRepeat) {
    presses++;
    k.nextRepeat = now + 0.15;
  }
  k.down = down;
}

void ReadDriver(double now) {
  Driver d;
  bool focused = GameFocused();
  PollHeldKey(g_speedUp, g_cfg.keySpeedUp, focused, now);
  PollHeldKey(g_speedDown, g_cfg.keySpeedDown, focused, now);
  if (focused) {
    auto down = [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; };
    d.gas = down('W');
    d.brake = down('S');
    d.steer = (down('A') ? 1.0f : 0.0f) - (down('D') ? 1.0f : 0.0f);
  }
  XINPUT_STATE xs;
  for (DWORD i = 0; i < XUSER_MAX_COUNT; i++) {
    if (XInputGetState(i, &xs) != ERROR_SUCCESS) continue;
    d.gas |= xs.Gamepad.bRightTrigger > 40;
    d.brake |= xs.Gamepad.bLeftTrigger > 40;
    float lx = xs.Gamepad.sThumbLX / 32767.0f;
    if (std::fabs(lx) > 0.25f && std::fabs(d.steer) < std::fabs(lx)) d.steer = -lx;
  }
  if (now < g_testGasUntil) d.gas = true;
  g_user = d;
}

void Measure(float dt) {
  Vehicle v = g_veh.handle;
  Vector3 sv = GET_ENTITY_SPEED_VECTOR(v, TRUE);
  float speed = sv.y;
  float heading = GET_ENTITY_HEADING(v);
  Vector3 pos = GET_ENTITY_COORDS(v, TRUE);
  Vector3 rot = GET_ENTITY_ROTATION(v, 2);
  if (g_m.valid && dt > 0) {
    float dx = pos.x - g_m.pos.x, dy = pos.y - g_m.pos.y, dz = pos.z - g_m.pos.z;
    if (std::sqrt(dx * dx + dy * dy + dz * dz) > 10.0f + 3.0f * std::fabs(speed) * dt) {
      // teleported: no sensor sees that, so restart the derived signals
      g_m.resets++;
      g_m.valid = false;
    }
  }
  if (g_m.valid && dt > 0) {
    // the physics' own yaw rate (left-positive, like openpilot's); differencing the heading is noisy per frame
    g_m.yawRate = GET_ENTITY_ROTATION_VELOCITY(v).z;
    float raw = (speed - g_m.v) / dt;
    float alpha = 1.0f - std::exp(-dt / 0.1f);
    if (std::fabs(raw) < 30) g_m.aMeas = std::clamp(g_m.aMeas + alpha * (raw - g_m.aMeas), -15.0f, 15.0f);
  } else {
    g_m.yawRate = 0;
    g_m.aMeas = 0;
  }
  g_m.v = speed;
  g_m.heading = heading;
  g_m.pos = pos;
  g_m.pitch = rot.x;
  g_m.roll = rot.y;
  // from the car's own axes, which leaves no doubt about the rotation's sign conventions
  Vector3 front = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(v, 0.0f, 1.0f, 0.0f), right = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(v, 1.0f, 0.0f, 0.0f);
  g_m.grade = std::asin(std::clamp(front.z - pos.z, -1.0f, 1.0f));
  g_m.bank = std::asin(std::clamp(pos.z - right.z, -1.0f, 1.0f));
  g_m.rotVel = GET_ENTITY_ROTATION_VELOCITY(v);
  g_m.collisions += HAS_ENTITY_COLLIDED_WITH_ANYTHING(v) ? 1 : 0;
  g_m.allWheels = IS_VEHICLE_ON_ALL_WHEELS(v);
  g_m.bodyHealth = GET_VEHICLE_BODY_HEALTH(v);
  if (g_veh.wheelLf >= 0) g_m.steerBone = GET_ENTITY_BONE_OBJECT_ROTATION(v, g_veh.wheelLf);
  g_m.valid = true;
}

// A pedal the game takes only from its edge up, asked for a share of what it gives there: whether it is on this frame.
// On for that share of the frames (a first-order sigma-delta, each choice kept `frames` frames), which the car answers
// as their mean: its speed and body show nothing of pulses a frame or two long.
bool Pulse(float share, int frames) {
  if (g_ctl.pulseLeft > 0) {
    g_ctl.pulseLeft--;
    return g_ctl.pulseOn;
  }
  g_ctl.pulse += std::clamp(share, 0.0f, 1.0f);
  g_ctl.pulseOn = g_ctl.pulse >= 1.0f;
  if (g_ctl.pulseOn) g_ctl.pulse -= 1.0f;
  g_ctl.pulseLeft = std::max(frames, 1) - 1;
  return g_ctl.pulseOn;
}

// The throttle that adds this much acceleration over coasting, this frame, and as `mean` what it comes to over the
// frames. The game ignores a throttle under its edge and gives most of its drive by 0.5 (measured with steertest: 0.3
// adds about 3.5 m/s^2, full throttle about 8).
float ThrottleFor(float drive, float &mean) {
  mean = 0;
  if (drive <= 0) return 0;
  bool pulsed = g_cfg.pedalPulse > 0;
  float edge = pulsed ? std::clamp(g_cfg.throttleEdge, 0.05f, 0.29f) : 0.15f;
  float least = pulsed ? std::clamp(g_cfg.throttleEdgeDrive, 0.1f, 3.4f) : 0.0f;
  if (drive < least) {
    mean = edge * drive / least;
    return Pulse(drive / least, g_cfg.pedalPulse) ? edge : 0.0f;
  }
  const float THROTTLE[] = {edge, 0.3f, 0.5f, 0.75f, 1.0f};
  const float DRIVE[] = {least, 3.5f, 6.3f, 7.5f, 8.1f};
  mean = 1.0f;
  for (int i = 1; i < 5; i++)
    if (drive < DRIVE[i]) {
      mean = THROTTLE[i - 1] + (THROTTLE[i] - THROTTLE[i - 1]) * (drive - DRIVE[i - 1]) / (DRIVE[i] - DRIVE[i - 1]);
      break;
    }
  return mean;
}

// The drive ThrottleFor gives this throttle for, from the pedal's edge up (the throttle's mean); full throttle and over
// limits nothing.
float DriveFor(float throttle) {
  bool pulsed = g_cfg.pedalPulse > 0;
  float edge = pulsed ? std::clamp(g_cfg.throttleEdge, 0.05f, 0.29f) : 0.15f;
  float least = pulsed ? std::clamp(g_cfg.throttleEdgeDrive, 0.1f, 3.4f) : 0.0f;
  if (throttle <= edge) return least * std::max(throttle, 0.0f) / edge;
  const float THROTTLE[] = {edge, 0.3f, 0.5f, 0.75f, 1.0f};
  const float DRIVE[] = {least, 3.5f, 6.3f, 7.5f, 8.1f};
  for (int i = 1; i < 5; i++)
    if (throttle < THROTTLE[i]) return DRIVE[i - 1] + (DRIVE[i] - DRIVE[i - 1]) * (throttle - THROTTLE[i - 1]) / (THROTTLE[i] - THROTTLE[i - 1]);
  return 1e9f;
}

// The brake that slows the car this much more than coasting does, likewise.
float BrakeFor(float beyond, float &mean) {
  mean = 0;
  if (beyond <= 0) return 0;
  if (g_cfg.pedalPulse <= 0) return mean = std::clamp(beyond / g_cfg.brakeGain, 0.0f, 1.0f);
  float edge = std::clamp(g_cfg.brakeEdge, 0.05f, 0.9f);
  float least = std::clamp(g_cfg.brakeEdgeGain, 0.1f, g_cfg.brakeGain - 0.5f);
  if (beyond < least) {
    mean = edge * beyond / least;
    return Pulse(beyond / least, g_cfg.pedalPulse) ? edge : 0.0f;
  }
  return mean = std::clamp(edge + (1.0f - edge) * (beyond - least) / (g_cfg.brakeGain - least), 0.0f, 1.0f);
}

void UpdateCurvGain(float dt, double now) {
  CurvGain &g = g_curvGain;
  constexpr double LAG = 0.15, TAU = 8.0;  // the game's steering response lag, s; forgetting time, s
  constexpr double STEADY = 0.3;  // s the bias must have held still before LAG: the wheels slew, at low speed for longer
  constexpr double PRIOR = 0.01 * 0.01;  // weight of curv_gain, as a steady bias of 0.01 would have
  double keep = g.schedule ? LAG + STEADY : LAG;
  while (g.applied.size() > 1 && g.applied[1].first <= now - keep) g.applied.pop_front();
  if (g.schedule && g_m.collisions != g.collisions) {
    g.collisions = g_m.collisions;
    g.cleanFrom = now + 1.0;
  }
  if (g.applied.empty() || g.applied.front().first > now - keep || g_m.v < (g.schedule ? 4.0f : 5.0f) || g_user.steer != 0) return;
  double a = std::min(1.0, dt / TAU), k = g_m.yawRate / g_m.v;
  if (!g.schedule) {
    double bias = g.applied.front().second;
    g.num += a * (k * bias - g.num);
    g.den += a * (bias * bias - g.den);
    // highway steering is a bias of a few thousandths
    if (g.den > 0.001 * 0.001) g.low = static_cast<float>(std::clamp(g.num / g.den, 0.3, 6.0));
  } else {
    float lo = 1e9f, hi = -1e9f, bias = 0;
    for (const auto &[t, b] : g.applied) {
      if (t > now - LAG) break;
      lo = std::min(lo, b), hi = std::max(hi, b), bias = b;
    }
    double x = bias * GainShape(g_m.v), predicted = g.low * x;
    // a curvature near the steering lock (about 0.3 1/m on the Model 3) no longer grows with the bias; and one far from
    // the prediction is the car sliding or bumping, not the steering
    bool clean = now >= g.cleanFrom && hi - lo < 0.01 && std::fabs(predicted) < 0.25 && std::fabs(k - predicted) < 0.02 + 0.5 * std::fabs(predicted);
    if (!clean) return;
    g.num += a * (k * x - g.num);
    g.den += a * (x * x - g.den);
    g.low = static_cast<float>(std::clamp((g.num + PRIOR * g.seed) / (g.den + PRIOR), 1.0, static_cast<double>(GAIN_MAX)));
  }
  if (now >= g.nextLog) {
    g.nextLog = now + 10;
    Log("curvature gain " + Num(g.At(g_m.v)) + (g.schedule ? " at " + Num(g_m.v) + " m/s, low-speed " + Num(g.low) : std::string(", unscheduled")));
  }
}

// While a control command steers the car the player's hands come off the wheel: an upper-body animation played beside
// the driving, so the car is still the player's. The `hands` command picks the clip, to try others in the game.
// One priority slot of TASK_SCRIPTED_ANIMATION, as the game's scripts lay it out: 22 script slots of 8 bytes.
union AnimSlot { int64_t raw; int i; float f; const char *s; };
struct ScriptedAnim {
  AnimSlot type, dict0, anim0, phase0, rate0, weight0, dict1, anim1, phase1, rate1, weight1, dict2, anim2, phase2, rate2, weight2,
      filter, blendIn, blendOut, timeToPlay, flags, ikFlags;
  ScriptedAnim() {
    std::memset(this, 0, sizeof *this);
    dict0.s = anim0.s = dict1.s = anim1.s = dict2.s = anim2.s = "";
    rate0.f = weight0.f = rate1.f = weight1.f = rate2.f = weight2.f = 1.0f;
    blendIn.f = blendOut.f = 0.125f;
    timeToPlay.i = -1;
  }
};
static_assert(sizeof(ScriptedAnim) == 22 * 8, "TASK_SCRIPTED_ANIMATION reads 22 script slots");

struct HandsOff {
  bool want = true, playing = false, armIk = true;
  // scripted: played through bone masks, so only the arms are posed and the head and the lean in the seat stay the
  // game's own; otherwise the whole upper body by TASK_PLAY_ANIM, which has no mask and is stopped while aiming
  bool scripted = true;
  std::string dict = "veh@std@ps@base", clip = "sit";
  // one animation in two slots, an arm each: the right one is weighted out while aiming or firing (the weapon's hand,
  // and the unarmed gesture's in third person), so the left stays; starting the animation anew for that would send the
  // left arm to the wheel and back. In first person with no weapon the gesture is the left hand's, and weighting out
  // the left slot (priority 0) does not free that arm in the game, so the whole pose is let go there instead.
  std::string filter = "BONEMASK_ARMONLY_L", aimFilter = "BONEMASK_ARMONLY_R";
  int flag = 49;
  std::string onDict, onClip, onFilter;  // what is playing, to stop or change that one
  Ped ped = 0;
  double armsBusyUntil = 0, nextPlay = 0, hornUntil = 0;
  float right = 1;  // the right arm's weight in the pose
  bool say = false;  // log what the pose does as aiming comes and goes
  int seen = -1;  // whether IS_ENTITY_PLAYING_ANIM answers for the pose: not known, no, yes
  float aimHold = 0.3f;
  double letGoAt = -10;
} g_hands;

void StepHandsOff(Ped ped, Vehicle v, bool driven, double now, float dt) {
  bool held = v && (IS_CONTROL_PRESSED(0, INPUT_VEH_AIM) || IS_CONTROL_PRESSED(0, INPUT_VEH_ATTACK));
  if (held) g_hands.armsBusyUntil = now + 0.2, g_hands.letGoAt = now;
  bool aiming = now < g_hands.armsBusyUntil;
  // the pose is let go for the game's own horn animation, and a little after so that tapping does not flap it
  if (v && IS_CONTROL_PRESSED(0, INPUT_VEH_HORN)) g_hands.hornUntil = now + 0.3;
  bool free = held || now - g_hands.letGoAt < g_hands.aimHold;
  bool leftHand = g_cfg.handsFpAim && v && GET_FOLLOW_VEHICLE_CAM_VIEW_MODE() == 4 && GET_SELECTED_PED_WEAPON(ped) == WEAPON_UNARMED;
  bool on = g_hands.want && driven && v && now >= g_hands.hornUntil && !(aiming && !g_hands.scripted) && !(free && leftHand) &&
            GET_PED_IN_VEHICLE_SEAT(v, -1, FALSE) == ped;
  if (on) {
    Hash model = GET_ENTITY_MODEL(v);
    on = !IS_THIS_MODEL_A_BIKE(model) && !IS_THIS_MODEL_A_QUADBIKE(model);
  }
  std::string filter = g_hands.scripted ? g_hands.filter + "+" + g_hands.aimFilter : "";
  bool changed = g_hands.onDict != g_hands.dict || g_hands.onClip != g_hands.clip || g_hands.onFilter != filter || g_hands.ped != ped;
  if (g_hands.playing && (!on || changed)) {
    STOP_ANIM_TASK(g_hands.ped, g_hands.onDict.c_str(), g_hands.onClip.c_str(), on ? -2.0f : -8.0f);
    SET_PED_CAN_ARM_IK(g_hands.ped, TRUE);
    g_hands.playing = false, g_hands.seen = -1;
  }
  if (!on) return;
  REQUEST_ANIM_DICT(g_hands.dict.c_str());
  if (!HAS_ANIM_DICT_LOADED(g_hands.dict.c_str())) return;
  // played again whenever the game drops it (a shunt): no more than twice a second, as a scripted animation
  // may not answer IS_ENTITY_PLAYING_ANIM
  bool there = IS_ENTITY_PLAYING_ANIM(ped, g_hands.dict.c_str(), g_hands.clip.c_str(), 3);
  if (g_hands.playing && g_hands.seen < 0 && now >= g_hands.nextPlay) {
    // whether the game answers for this animation at all: if not, asking again would start it anew twice a second,
    // each time with both arms at full weight (the right arm snapping back to the pose after aiming)
    g_hands.seen = there ? 1 : 0;
    Log(std::string("hands: the game ") + (there ? "reports" : "does not report") + " the pose as playing" + (there ? "" : "; it is not started again when dropped"));
  }
  if (g_hands.say) {
    static bool wasThere = false, wasAiming = false;
    if (there != wasThere || aiming != wasAiming) Log(std::string("hands: ") + (aiming ? "aiming" : "not aiming") + ", pose " + (there ? "playing" : "not playing") + ", right arm weight " + Num(g_hands.right));
    wasThere = there, wasAiming = aiming;
  }
  if (!g_hands.playing || (g_hands.seen == 1 && now >= g_hands.nextPlay && !there)) {
    if (g_hands.say) Log("hands: pose started" + std::string(g_hands.playing ? " again" : ""));
    if (g_hands.scripted) {
      ScriptedAnim left, right, none;
      for (ScriptedAnim *a : {&left, &right}) {
        a->type.i = 1;
        a->dict0.s = g_hands.dict.c_str(), a->anim0.s = g_hands.clip.c_str();
        a->flags.i = g_hands.flag & ~16;  // the mask says which bones, not the upper-body flag
      }
      left.filter.i = static_cast<int>(GET_HASH_KEY(g_hands.filter.c_str()));
      right.filter.i = static_cast<int>(GET_HASH_KEY(g_hands.aimFilter.c_str()));
      TASK_SCRIPTED_ANIMATION(ped, &left, &right, &none, 0.4f, 0.25f);  // blends in seconds here, not TASK_PLAY_ANIM's speeds
    } else {
      TASK_PLAY_ANIM(ped, g_hands.dict.c_str(), g_hands.clip.c_str(), 4.0f, 2.0f, -1, g_hands.flag, 0.0f, FALSE, FALSE, FALSE);
    }
    g_hands.nextPlay = now + (g_hands.seen < 0 ? 1.0 : 0.5);
  }
  if (g_hands.scripted) {
    // A slot's weight is a share of that slot, not of the arm: any at all shows the pose in full and none lets the
    // game's own arm through, so there is no fading it. An arm is let go while aim or attack is held and for aimHold
    // after (the game putting the weapon away), then takes the pose again.
    g_hands.right = free ? 0.0f : 1.0f;
    SET_ANIM_WEIGHT(ped, g_hands.right, 1, 0, TRUE);
  }
  SET_PED_CAN_ARM_IK(ped, g_hands.armIk);
  g_hands.playing = true, g_hands.ped = ped, g_hands.onDict = g_hands.dict, g_hands.onClip = g_hands.clip, g_hands.onFilter = filter;
}

void ApplyControls(float dt, double now) {
  Vehicle veh = g_veh.handle;
  if (now < g_test.until) {
    // the pedals held (or pulsed: `share` of the frames) with nothing else in the loop, to measure what the car does
    // with them; the brake only when one is asked for
    SET_VEHICLE_STEER_BIAS(veh, g_test.bias);
    bool on = g_test.share >= 1.0f || Pulse(g_test.share, g_test.frames);
    if (g_ctl.holding) SET_VEHICLE_HANDBRAKE(veh, FALSE);
    g_ctl.holding = false;
    SET_CONTROL_VALUE_NEXT_FRAME(0, INPUT_VEH_ACCELERATE, on ? g_test.throttle : 0.0f);
    if (g_test.brake > 0) SET_CONTROL_VALUE_NEXT_FRAME(0, INPUT_VEH_BRAKE, on ? g_test.brake : 0.0f);
    g_ctl.steerOut = g_test.bias, g_ctl.throttleOut = g_test.throttle * std::min(g_test.share, 1.0f), g_ctl.brakeOut = g_test.brake * std::min(g_test.share, 1.0f);
    if (now >= g_test.nextLog) {
      g_test.nextLog = now + 0.1;
      float curv = std::fabs(g_m.v) > 1 ? g_m.yawRate / g_m.v : 0;
      Log("steertest bias " + Num(g_test.bias) + " throttle " + Num(g_test.throttle) + " brake " + Num(g_test.brake) + " share " + Num(g_test.share) +
          " v " + Num(g_m.v) + " accel " + Num(g_m.aMeas) + " yawRate " + Num(g_m.yawRate) + " curvature " + Num(curv) +
          " wheel angle " + Num(std::atan(curv * g_veh.wheelBase) / DEG) + " deg, bone " + Vec(g_m.steerBone));
    }
    return;
  }
  // A command older than CTL_LIVE_S: the bridge or the map driver held up a moment. Going forwards it is kept to until
  // CTL_HOLD_S (stale): the last curvature steered, its acceleration no more than 0 and the throttle no higher than it
  // was, the summed errors left as they are. Past that, or while backing, the controls are let go; the summed errors
  // are kept over a lapse shorter than CTL_RESET_S, so the car takes up again as it was
  constexpr double CTL_LIVE_S = 0.3, CTL_HOLD_S = 0.5, CTL_RESET_S = 2.0;
  double age = now - g_ctl.t;
  bool stale = g_ctl.active && age >= CTL_LIVE_S && age < CTL_HOLD_S && g_ctl.reverse <= 0 && g_ctl.gear > 0;
  bool live = g_ctl.active && (age < CTL_LIVE_S || stale);
  if (!live) {
    if (g_ctl.wasLive) ReleaseControls();
    g_ctl.wasLive = false;
    g_curvGain.applied.clear();
    if (!g_ctl.active || age >= CTL_RESET_S) g_ctl.latI = g_ctl.lonI = g_ctl.climbUp = 0;
    g_ctl.drive = g_ctl.climbStood = 0;
    g_ctl.braking = g_ctl.climbCap = false;
    g_ctl.steerOut = g_ctl.throttleOut = g_ctl.brakeOut = 0;
    return;
  }
  g_ctl.wasLive = true;
  float speed = g_m.v;

  // lateral: the game's steer bias sets a path curvature proportional to it, so feed forward the bias for the curvature,
  // and integrate the yaw rate error
  float v = std::max(speed, 3.0f);
  float yawTarget = g_ctl.curvature * v;
  UpdateCurvGain(dt, now);
  float gain = g_curvGain.At(speed);
  if (!stale) g_ctl.latI = std::clamp(g_ctl.latI + g_cfg.latKi * (yawTarget - g_m.yawRate) / (gain * v) * dt, -0.05f, 0.05f);
  if (speed < 3.0f) g_ctl.latI *= std::max(0.0f, 1.0f - dt);
  float steer = std::clamp(g_ctl.curvature / gain + g_ctl.latI + 0.15f * g_user.steer, -0.3f, 0.3f);
  g_curvGain.applied.emplace_back(now, steer);
  if (now < g_latLogUntil)
    Log("lat v " + Num(speed) + " curv " + Num(g_ctl.curvature) + " yawTarget " + Num(yawTarget) + " yawRate " + Num(g_m.yawRate) +
        " steer " + Num(steer) + " latI " + Num(g_ctl.latI) + " gain " + Num(gain) + " dt " + Num(dt) + " cmdAge " + Num(now - g_ctl.t));
  // sets the wheel angle directly; the steering control input goes through the game's smoothing and speed scaling
  SET_VEHICLE_STEER_BIAS(g_veh.handle, steer);

  // longitudinal, as the Slow Roads bridge: requested acceleration plus a bounded integral on the measured one
  float accel = stale ? std::min(g_ctl.accel, 0.0f) : g_ctl.accel;
  auto pedals = [&](float throttle, float brake, float throttleMean, float brakeMean, bool lights) {
    SET_CONTROL_VALUE_NEXT_FRAME(0, INPUT_VEH_ACCELERATE, throttle);
    SET_CONTROL_VALUE_NEXT_FRAME(0, INPUT_VEH_BRAKE, brake);
    // the game lights the brake lights with its brake pedal alone, and most slowing here is done without it (coasting,
    // the handbrake); set each frame they are wanted, as the native asks
    if (g_cfg.brakeLights && lights) SET_VEHICLE_BRAKE_LIGHTS(veh, TRUE);
    else if (g_ctl.braking) SET_VEHICLE_BRAKE_LIGHTS(veh, FALSE);
    g_ctl.braking = g_cfg.brakeLights && lights;
    g_ctl.steerOut = steer;
    g_ctl.throttleOut = throttleMean;
    g_ctl.brakeOut = brakeMean;
  };
  auto handbrake = [&](bool on) {
    if (on != g_ctl.holding) SET_VEHICLE_HANDBRAKE(veh, on);
    g_ctl.holding = on;
  };
  // One gear at a time, as a driver does it: the car is brought to a stand and held there SHIFT_S before the other gear
  // is taken. The game has no gear lever: its brake pedal backs a standing car up and its throttle drives it on, so
  // going from one pedal straight to the other is a gear change on the move, with the reverse lights on and off.
  constexpr float REST_MPS = 0.15f;
  constexpr double SHIFT_S = 0.4;
  if (std::fabs(speed) >= REST_MPS) g_ctl.restFrom = -1;
  else if (g_ctl.restFrom < 0) g_ctl.restFrom = now;
  int want = g_ctl.reverse > 0 && !g_user.gas ? -1 : 1;
  // Backing, the car is braked with the throttle, as the game itself does it (as its brake pedal brakes a car going
  // forwards): the handbrake locks the rear wheels, and backing down a steep slope the car slewed round and slid off its
  // line. Only while it backs at REV_BRAKE_MPS or more, so that the throttle never takes it forwards.
  constexpr float REV_BRAKE_MPS = 0.5f;
  if (g_ctl.gear < 0) g_ctl.gradeF += (1.0f - std::exp(-dt / 0.4f)) * (g_m.grade - g_ctl.gradeF);
  auto brakeBacking = [&](float over) {
    // over: m/s faster backwards than wanted, braked towards 0.3 (inside the switch's band, so that down a steep slope
    // the throttle holds the car rather than going on and off): gravity's pull down the slope behind (the car facing up
    // it) less what coasting takes, and a share of the rest summed
    float lag = over - 0.3f;
    g_ctl.revB = std::clamp(g_ctl.revB + 1.5f * lag * dt, -2.0f, 8.0f);
    float pull = std::max(9.81f * std::sin(g_ctl.gradeF), 0.0f), coast = g_cfg.coastAccel + g_cfg.coastPerSpeed * std::fabs(speed);
    float mean = 0, throttle = BrakeFor(pull - coast + 2.0f * lag + g_ctl.revB, mean);
    if (throttle > 0) throttle = std::clamp(throttle, g_cfg.throttleEdge, 0.6f);
    handbrake(false);
    pedals(throttle, 0, std::min(mean, 0.6f), 0, true);
  };
  if (want != g_ctl.gear) {
    if (g_user.gas || (g_ctl.restFrom >= 0 && now - g_ctl.restFrom >= SHIFT_S)) {
      g_ctl.gear = want;
      g_ctl.tooFast = false;
    } else if (g_ctl.gear < 0 && speed < -REV_BRAKE_MPS) {
      g_ctl.lonI = 0;
      brakeBacking(-speed);
      return;
    } else if (g_ctl.gear < 0 || speed < 0.5f) {
      // to a stand with the handbrake (neither pedal brakes a car both ways), and held
      g_ctl.lonI = 0;
      handbrake(true);
      pedals(0, 0, 0, 0, true);
      return;
    } else {
      accel = std::min(accel, -2.0f);  // still going forwards: braked for as any stop is, below
    }
  }
  if (g_ctl.gear < 0) {
    // backing up (the map driver clearing a deadlock, or turning round): the game's brake pedal is the reverse gear's
    // throttle, and is taken only from its edge up like the other. It is kept at its edge or over for as long as the car
    // backs: let go and taken up again, the game goes out of reverse and back, and the reverse lights flicker. At its
    // edge it about holds the speed.
    g_ctl.lonI = 0;
    float err = speed + g_ctl.reverse;  // > 0: not going back fast enough
    // backing up a slope (the car facing down it) gravity takes what the pedal at its edge gives, and the car stood: the
    // pedal for the grade as the throttle has it going forwards (REV_PER_ACCEL from reverseGain's 0.07 over the edge for
    // 1.5 m/s^2), and a share summed while it is still short
    constexpr float REV_PER_ACCEL = 0.047f, REV_I_MAX = 0.3f;
    float climb = std::max(-9.81f * std::sin(g_ctl.gradeF), 0.0f);
    g_ctl.revI = err > 0.2f ? std::min(g_ctl.revI + 0.1f * err * dt, REV_I_MAX) : std::max(g_ctl.revI - 0.2f * dt, 0.0f);
    g_ctl.drive = 0;
    // backing down a slope the car gains speed with the pedal at its edge: the pedal let go and the throttle brakes it
    // (the reverse lights go out meanwhile)
    g_ctl.tooFast = speed < -REV_BRAKE_MPS && err < (g_ctl.tooFast ? -0.2f : -0.5f);
    if (g_ctl.tooFast) {
      brakeBacking(-err);
      return;
    }
    float edge = g_cfg.pedalPulse > 0 ? g_cfg.brakeEdge : 0.15f;
    float brake = std::clamp(edge + g_cfg.reverseGain * err + REV_PER_ACCEL * climb + g_ctl.revI, edge, 0.9f);
    handbrake(false);
    pedals(0, brake, 0, brake, false);
    return;
  }
  g_ctl.revI = g_ctl.revB = 0;
  bool stopped = std::fabs(speed) < 0.3f;
  if (stopped && accel <= 0) {
    g_ctl.lonI = 0;  // holding at a stop can't decelerate further; integrating that would block pulling away
  } else if (!stale) {
    // upward the integral may reach full throttle: at speed the game's drive falls well short of the flat throttle table.
    // Downward it may cancel the slope term too, up or down: up steep climbs the car drives harder than table plus slope
    // term, and down steep descents it brakes less than asked (held at -1.5 there it ran 0.8 m/s over the speed asked).
    // Past -1.5 it falls only LON_SLOPE_FALL a second, so a wheel's kick does not starve the throttle after it.
    constexpr float LON_FLOOR = -1.5f, LON_SLOPE_FALL = 1.0f;
    float was = g_ctl.lonI, next = g_ctl.lonI + 2.0f * (accel - g_m.aMeas) * dt;
    if (next < LON_FLOOR) next = std::max(next, std::min(was, LON_FLOOR) - LON_SLOPE_FALL * dt);
    g_ctl.lonI = std::clamp(next, LON_FLOOR - 9.81f * std::fabs(std::sin(g_ctl.gradeF)), 6.0f);
    if (stopped) g_ctl.lonI = std::max(0.0f, g_ctl.lonI);
    // not wound up while the grip hold or a climb's ceiling keeps the throttle back: let go, it took the throttle from a
    // third to full in 0.5 s
    if (now < g_ctl.gripUntil || g_ctl.climbCap) g_ctl.lonI = std::min(g_ctl.lonI, was);
  }
  if (g_user.gas) g_ctl.lonI = 0;
  // a real Model 3 delivers the requested acceleration on any grade (openpilot sends it open loop), so add what gravity
  // takes away; the coasting model and throttle table are flat-road ones. The body pitches over every bump of a rough
  // track, and a nose thrown up for a moment asked for full throttle on a loose climb: the grade is taken through 0.4 s,
  // and only followed down while a wheel is off the ground (a nose thrown up over a rock step launches the car otherwise).
  float toward = g_m.allWheels ? g_m.grade : std::min(g_m.grade, g_ctl.gradeF);
  g_ctl.gradeF += (1.0f - std::exp(-dt / 0.4f)) * (toward - g_ctl.gradeF);
  float grade = 9.81f * std::sin(g_ctl.gradeF);
  // Grip: with the car gaining speed far faster than asked (a wheel spun on loose ground and caught, kicking the car up a
  // climb at twice the speed asked), the throttle is held back to GRIP_DRIVE for a moment. Not for a wheel off the
  // ground: on a rough track one is, a third of the time, and held back then the car stalled on a steep climb.
  constexpr float GRIP_DRIVE = 4.0f, KICK = 6.0f;
  if (!g_user.gas && speed > 3.0f && g_m.aMeas > std::max(accel, 0.0f) + KICK) {
    if (now >= g_ctl.gripUntil) g_ctl.gripCuts++;
    g_ctl.gripUntil = now + 0.5;
  }
  bool grip = now < g_ctl.gripUntil;
  // all the braking asked for goes through, down to what full brake gives
  float u = std::clamp(std::clamp(accel, -12.0f, 2.5f) + g_ctl.lonI, -12.0f, 8.5f) + grade;
  // Up a steep climb the throttle is kept to CLIMB_MARGIN over what holds the car's speed there (CLIMB_HOLD, measured on
  // the test car), less as slowing is asked: over it a wheel spins on the loose ground and catches, and the car is kicked
  // up to twice the speed asked (drive logs 3-4 Dec, climbs over 0.35 rad: a kick within 0.6 s after 40-75 % of the
  // ticks the throttle was 0.1 over the hold, 5-8 % under it). A hill start's throttle, the slope term over the coasting
  // (full throttle up 0.8 rad), is kept to it too. Once it has held the car short CLIMB_STALL_S (standing, not gaining
  // speed; rolling back; or losing speed while asked to gain), the ceiling rises CLIMB_STALL_RISE a second, so a climb
  // it does not hold is still made, by a heavier car than the test car too; it comes back down only while the car still
  // gains speed, or off the climb.
  constexpr float CLIMB_GRADE = 0.25f, CLIMB_HOLD0 = 0.27f, CLIMB_HOLD_PER_RAD = 0.35f, CLIMB_MARGIN = 0.06f, CLIMB_STALL_RISE = 0.15f;
  constexpr float CLIMB_STALL_S = 0.5f;
  auto climbCeiling = [&]() {
    return CLIMB_HOLD0 + CLIMB_HOLD_PER_RAD * g_ctl.gradeF + CLIMB_MARGIN * std::clamp(1.0f + accel, 0.0f, 1.0f) + g_ctl.climbUp;
  };
  auto climbShort = [&](bool held) {
    g_ctl.climbStood = held ? g_ctl.climbStood + dt : 0.0f;
    if (g_ctl.climbStood > CLIMB_STALL_S) g_ctl.climbUp = std::min(g_ctl.climbUp + CLIMB_STALL_RISE * dt, 0.5f);
  };
  if (speed < -0.5f && !g_user.gas) {
    // rolling backwards with no reverse asked for (a hill): the throttle stops it (the brake would back it up more)
    handbrake(false);
    // at least what holds the car against the grade: at the pedal's edge alone it rolled back down a 45 % climb for 20 s
    float holdMean = 0;
    ThrottleFor(std::max(grade, 0.0f) + 1.0f, holdMean);
    g_ctl.drive = std::max(grade, 0.0f) + 1.0f;  // driving on, the throttle rises from there
    float throttle = std::clamp(std::max(-0.4f * speed, holdMean), std::max(0.2f, g_cfg.pedalPulse > 0 ? g_cfg.throttleEdge : 0.0f), 0.8f);
    // asked on up a climb, no less than its ceiling, which goes on rising: the hold above is the test car's, under the
    // ceiling, and a heavier car rolled back on it
    if (accel > 0 && g_ctl.gradeF > CLIMB_GRADE) {
      climbShort(true);
      g_ctl.climbCap = true;
      throttle = std::max(throttle, std::min(climbCeiling(), 1.0f));
    }
    pedals(throttle, 0, throttle, 0, false);
    return;
  }
  // throttle gives anything above coasting, including most slowing down; the brake only what's beyond it
  float coast = -(g_cfg.coastAccel + g_cfg.coastPerSpeed * std::fabs(speed));
  bool hard = u < coast;
  // The game's brake reverses a stopped car, so a stop is held with the handbrake like a car's brake hold. It bites at
  // once, so it comes on only when the car all but stands (holdSpeed): the slowing asked for is what brings the car
  // there, and the stop ends as gently as it was asked to. Braked harder than coasting, it comes on at 0.5 m/s, before
  // the brake pedal can back the car up. Kept until the command is clearly to go.
  bool hold = !g_user.gas && (g_ctl.holding ? accel < 0.1f && std::fabs(speed) < 0.5f
                                             : accel < 0 && speed > -0.5f && speed < (hard ? 0.5f : std::min(g_cfg.holdSpeed, 0.5f)));
  handbrake(hold);
  float throttle = 0, brake = 0, throttleMean = 0, brakeMean = 0;
  // the throttle's drive rises at most DRIVE_RISE a second (a jump from part to full throttle spun a wheel on a climb,
  // and pulling away at full throttle spun them on loose ground); it falls at once. Pulling away it rises from what holds
  // the car against the grade, so that a hill start doesn't roll back first
  constexpr float DRIVE_RISE = 8.0f;
  float from = speed < 3.0f ? std::max(g_ctl.drive, std::max(grade, 0.0f) + g_cfg.coastAccel) : g_ctl.drive;
  float drive = hold || hard ? 0.0f : std::min(u - coast, from + DRIVE_RISE * dt);
  if (grip) drive = std::min(drive, GRIP_DRIVE);
  if (stale) drive = std::min(drive, g_ctl.drive);
  g_ctl.climbCap = false;
  if (!hold && !hard && !g_user.gas && g_ctl.gradeF > CLIMB_GRADE) {
    float most = DriveFor(climbCeiling());
    if (drive > most) {
      drive = most;
      g_ctl.climbCap = true;
      // rolling back counts whatever aMeas says: the body's bounce swung it over 0.3 twice a second, and the count
      // never reached CLIMB_STALL_S
      climbShort(speed < 0.0f || (speed < 0.5f ? g_m.aMeas < 0.3f : accel > 0.0f && g_m.aMeas < -0.3f));
    }
  }
  if (!g_ctl.climbCap) g_ctl.climbStood = 0;
  if (g_ctl.gradeF <= CLIMB_GRADE || (speed > 2.0f && g_m.aMeas > 0.3f)) g_ctl.climbUp = std::max(g_ctl.climbUp - 2.0f * CLIMB_STALL_RISE * dt, 0.0f);
  g_ctl.drive = std::max(drive, 0.0f);
  if (hold) {
  } else if (hard) {
    brake = BrakeFor(coast - u, brakeMean);
  } else {
    throttle = ThrottleFor(drive, throttleMean);
  }
  if (g_user.gas) throttle = throttleMean = 1.0f;
  // the lights as a car's own show them: braking, held, or slowed about as hard as its brake lights come on for
  bool lights = !g_user.gas && (hold || hard || accel < (g_ctl.braking ? -0.3f : -0.8f));
  pedals(throttle, brake, throttleMean, brakeMean, lights);
}

// what a steering angle sensor would show, as the curvature the car follows: the yaw rate's, which the bridge turns into
// an angle through openpilot's own learned vehicle model. Below walking pace that's undefined, so the commanded steering.
float SteerCurvature() {
  if (g_m.v > 2.0f) return g_m.yawRate / g_m.v;
  return g_ctl.wasLive ? g_ctl.steerOut * g_curvGain.At(g_m.v) : 0.0f;
}

void SetIndicator(int indicator) {
  g_indicator = indicator;
  if (g_veh.handle) {
    // turnSignal 1 is the left light, 0 the right
    SET_VEHICLE_INDICATOR_LIGHTS(g_veh.handle, 1, g_indicator == 1);
    SET_VEHICLE_INDICATOR_LIGHTS(g_veh.handle, 0, g_indicator == 2);
  }
}

void PressArrow(bool right) {
  (right ? g_rightPresses : g_leftPresses)++;
  (right ? g_rightCount : g_leftCount)++;
}

void UpdateIndicator() {
  int left = g_leftPresses.exchange(0), right = g_rightPresses.exchange(0);
  if (g_bridgeArrows) return;
  int indicator = g_indicator;
  if (left) indicator = indicator == 1 ? 0 : 1;
  if (right) indicator = indicator == 2 ? 0 : 2;
  if (indicator != g_indicator) SetIndicator(indicator);
}

void DrawText(const std::string &text, float x, float y, float scale, int r, int g, int b, int a = 255) {
  if (g_shot.on && g_shot.hud) return;
  SET_TEXT_FONT(4);
  SET_TEXT_SCALE(scale, scale);
  SET_TEXT_COLOUR(r, g, b, a);
  SET_TEXT_OUTLINE();
  SET_TEXT_WRAP(0.0f, x);
  SET_TEXT_JUSTIFICATION(2);
  BEGIN_TEXT_COMMAND_DISPLAY_TEXT("STRING");
  ADD_TEXT_COMPONENT_SUBSTRING_PLAYER_NAME(text.c_str());
  END_TEXT_COMMAND_DISPLAY_TEXT(0.0f, y, 0);
}

// a grab with the HUD or the map's lines hidden (g_shot): asked of the present hook once they have been hidden for
// SHOT_TICKS ticks, and over once it has its frame or is given up
void StepShot(double now) {
  if (!g_shot.on) return;
  if (!g_shot.armed) {
    if (++g_shot.ticks < SHOT_TICKS) return;
    g_shot.armed = present_hook::RequestGrab(g_shot.path, g_shot.w, g_shot.q, g_shot.wait, g_shot.quiet);
    if (!g_shot.armed) {
      Log("grab " + g_shot.path + ": not taken (one pending)");
      g_shot.on = false;
    }
    g_shot.until = now + g_shot.wait + 0.5;
    return;
  }
  if (!present_hook::GrabWaiting() || now > g_shot.until) g_shot.on = false;
}

// the car's speed and openpilot's set speed at the right of the screen, green while engaged, and the bridge's last event
void DrawSpeed(double now) {
  bool fresh = now - g_hud.t < 1.0;
  float toUnit = g_hud.metric ? 3.6f : 2.23694f;
  int r = 255, g = 255, b = 255;
  if (fresh && g_hud.engaged) r = 80, g = 220, b = 100;
  DrawText(std::to_string(static_cast<int>(std::lround(g_m.v * toUnit))) + (g_hud.metric ? " km/h" : " mph"), 0.985f, 0.74f, 0.9f, r, g, b);
  std::string set = fresh && g_hud.setKph > 0 ? std::to_string(static_cast<int>(std::lround(g_hud.setKph * (g_hud.metric ? 1.0f : 0.621371f)))) : "-";
  // the road's posted limit, where whoever drives gives one (the map driver)
  std::string limit = fresh && g_hud.limitKph > 0 ? "LIMIT " + std::to_string(static_cast<int>(std::lround(g_hud.limitKph * (g_hud.metric ? 1.0f : 0.621371f)))) + "   " : "";
  DrawText(limit + "SET " + set, 0.985f, 0.795f, 0.55f, 200, 200, 200);
  float row = 0.835f;
  if (fresh && g_hud.engaged && !g_hud.action.empty()) {
    DrawText(g_hud.action, 0.985f, row, 0.52f, 255, 255, 255);
    row += 0.029f;
    for (const std::string *line : {&g_hud.activity, &g_hud.rules, &g_hud.traffic}) {
      if (line->empty()) continue;
      DrawText(*line, 0.985f, row, 0.40f, 205, 205, 205);
      row += 0.022f;
    }
  }
  if (now < g_event.until) {
    const double fade = std::min(1.0, (g_event.until - now) / EVENT_FADE);
    DrawText(g_event.text, 0.985f, row + 0.005f, 0.43f, 230, 230, 230, static_cast<int>(255 * fade));
  }
}

// The map driver's indicator as a small green arrow beside the speed and limit ({"type": "ind", "side": ...},
// sent as it changes and every second), shown while the last is under IND_STALE s old: lit from the moment the side
// changes, then flashing at IND_HZ. No native reads the car's own lamps' flash, so it keeps its own time.
constexpr double IND_HZ = 1.5, IND_DUTY = 0.5, IND_STALE = 3.0;
constexpr float IND_LX = 0.862f, IND_RX = 0.888f, IND_Y = 0.758f, IND_GROW = 0.35f;  // small, just left of the speed (DrawSpeed, right-aligned at 0.985)
struct IndArrows {
  int side = 0;  // 0 none, 1 left, 2 right
  double since = 0, t = -1e9;
} g_indArrows;

// a solid arrow centred at x, y (screen fractions): a shaft, and a head narrowing to its tip in columns of rectangles
void DrawArrow(float x, float y, bool right, float grow, int r, int g, int b, int a) {
  constexpr int COLS = 14;
  const float head = 0.030f * grow, tall = 0.066f * grow, shaft = 0.024f * grow, thick = 0.026f * grow;
  float dir = right ? 1.0f : -1.0f, base = x - dir * (head + shaft) / 2;
  DRAW_RECT(base + dir * shaft / 2, y, shaft, thick, r, g, b, a, FALSE);
  for (int i = 0; i < COLS; i++) {
    float f = (i + 0.5f) / COLS;
    DRAW_RECT(base + dir * (shaft + head * f), y, head / COLS * 1.05f, tall * (1.0f - f), r, g, b, a, FALSE);
  }
}

void DrawIndArrows(double now) {
  const IndArrows &k = g_indArrows;
  if (!k.side || now - k.t > IND_STALE || (g_shot.on && g_shot.hud)) return;
  bool lit = std::fmod((now - k.since) * IND_HZ, 1.0) < IND_DUTY;  // flashes green and dark green, never gone while on
  float x = k.side == 2 ? IND_RX : IND_LX;
  DrawArrow(x, IND_Y, k.side == 2, IND_GROW * 1.18f, 0, 0, 0, 150);  // a dark edge, to stand out on a bright road
  if (lit) DrawArrow(x, IND_Y, k.side == 2, IND_GROW, 70, 230, 90, 255);
  else DrawArrow(x, IND_Y, k.side == 2, IND_GROW, 20, 85, 35, 255);
}

// scales a 16-bit PCM WAV's samples in place; any other WAV plays as it is
void ScaleWav(std::vector<char> &wav, float volume) {
  if (volume >= 1.0f || wav.size() < 12 || memcmp(wav.data(), "RIFF", 4) || memcmp(wav.data() + 8, "WAVE", 4)) return;
  bool pcm16 = false;
  for (size_t i = 12; i + 8 <= wav.size();) {
    uint32_t n;
    memcpy(&n, wav.data() + i + 4, 4);
    size_t body = i + 8, end = std::min<size_t>(wav.size(), body + n);
    if (!memcmp(wav.data() + i, "fmt ", 4) && end - body >= 16) {
      uint16_t tag, bits;
      memcpy(&tag, wav.data() + body, 2);
      memcpy(&bits, wav.data() + body + 14, 2);
      pcm16 = tag == WAVE_FORMAT_PCM && bits == 16;
    } else if (!memcmp(wav.data() + i, "data", 4)) {
      for (size_t k = body; pcm16 && k + 2 <= end; k += 2) {
        int16_t v;
        memcpy(&v, wav.data() + k, 2);
        v = static_cast<int16_t>(std::lround(v * volume));
        memcpy(wav.data() + k, &v, 2);
      }
      return;
    }
    i = body + n + (n & 1);
  }
}

// one of openpilot's sounds, the gta5op folder's sounds\<name>.wav, at sound_volume through the game's own audio session
// (so its volume in Windows' mixer applies too); a newer sound cuts off an older one
void PlayEventSound(const std::string &name) {
  if (!g_cfg.sounds || name.empty()) return;
  if (!std::all_of(name.begin(), name.end(), [](char c) { return std::islower(static_cast<unsigned char>(c)) || c == '_'; })) {
    Log("sound: not a sound's name: " + name.substr(0, 40));
    return;
  }
  // PlaySound reads an async sound's memory while it plays: kept until CoreShutdown stops it
  static std::unordered_map<std::string, std::vector<char>> cache;
  auto it = cache.find(name);
  if (it == cache.end()) {
    std::ifstream f(g_dir + L"\\sounds\\" + std::wstring(name.begin(), name.end()) + L".wav", std::ios::binary);
    std::vector<char> wav((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    ScaleWav(wav, g_cfg.soundVolume);
    it = cache.emplace(name, std::move(wav)).first;
  }
  const std::vector<char> &wav = it->second;
  bool riff = wav.size() >= 12 && !memcmp(wav.data(), "RIFF", 4) && !memcmp(wav.data() + 8, "WAVE", 4);
  // a checkout without its Git LFS files has small text pointers in place of openpilot's WAVs
  std::string result = wav.empty() ? "no sounds\\" + name + ".wav"
                       : !riff     ? "not a WAV (a Git LFS pointer?)"
                       : PlaySoundW(reinterpret_cast<LPCWSTR>(wav.data()), nullptr, SND_MEMORY | SND_ASYNC | SND_NODEFAULT)
                           ? "playing"
                           : "PlaySound failed";
  Log("sound: " + name + ", " + std::to_string(wav.size()) + " bytes: " + result);
}

// "Bookmarked" for a moment after each mark, so a press is known to have landed
void DrawMarked(double now) {
  static int seen = 0;
  static double until = 0;
  int n = g_markPresses.load();
  if (n != seen) seen = n, until = now + 2.0;
  if (now < until) DrawText("Bookmarked " + std::to_string(n), 0.985f, 0.69f, 0.55f, 255, 210, 80);
}

// The mark key asks for a note in the game's own text box: Enter keeps the mark (the note may be empty), Esc drops it.
// The box waits (markPending) until the bridge has its pictures of the moment, which it says with markReady, or for
// MARK_WAIT_S at most: a grab hides the HUD but not the box
std::atomic<int> g_markAsk{0};
std::atomic<bool> g_typing{false};  // the text box is up: keys are the note's, not the plugin's
std::string g_markNote;
double g_markPending = 0;  // when the key was pressed, while the box waits
bool g_markReady = false;
constexpr double MARK_WAIT_S = 2.0;
// a recorded drive's note uses the same box (StepRecord): its pictures were taken as the drive began, so it opens at once;
// so does a behaviour report's (the report key), as the map driver kept its report at the press
bool g_driveNote = false;  // the next box asked for is a drive's
bool g_reportNote = false;  // or a behaviour report's
bool g_markDrive = false;  // the box up, or last up, is a drive's: the state's markFor
bool g_markReport = false;  // or a behaviour report's

void MarkNote(double now) {
  if (!g_typing) {
    if (!g_markPending) {
      if (!g_markAsk.exchange(0)) return;
      g_markPending = now, g_markDrive = g_driveNote, g_markReport = g_reportNote, g_markReady = g_markDrive || g_markReport;
      g_driveNote = g_reportNote = false;
    }
    if (!g_markReady && g_link.Connected() && now - g_markPending < MARK_WAIT_S) return;
    Log(std::string(g_markDrive ? "drive" : g_markReport ? "report" : "mark") + ": the text box opens " + Num(now - g_markPending) + " s after the key" + (g_markReady ? "" : ", without word of the pictures"));
    g_markPending = 0;
    DISPLAY_ONSCREEN_KEYBOARD(0, "", "", "", "", "", "", 250);  // no stock title: they name a length that is not this one
    g_typing = true;
    return;
  }
  int state = UPDATE_ONSCREEN_KEYBOARD();
  if (state == 0) return;
  if (state == 1) {
    const char *text = GET_ONSCREEN_KEYBOARD_RESULT();
    g_markNote = text ? text : "";
    (g_markReport ? g_reportNotes : g_markPresses)++;
  }
  g_typing = false;
  g_markAsk = 0;
}

std::string MarkState() {
  std::string note;
  for (char c : g_markNote)
    if (c >= 32 && c < 127) note += c == '"' ? '\'' : c == '\\' ? '/' : c;
  return std::string(",\"marking\":") + (g_typing ? "true" : "false") + ",\"markPending\":" + (g_markPending ? "true" : "false") +
         ",\"markNote\":\"" + note + "\",\"markFor\":\"" + (g_markDrive ? "drive" : g_markReport ? "report" : "mark") + "\",\"reportNotes\":" + std::to_string(g_reportNotes.load());
}

// The record key (F9) or the record command starts and stops a recording of the player's own driving, and at the stop
// asks for a note in the mark's box (Enter keeps the drive, Esc drops it). Only while the player drives: never while
// the map driver's controls or the AI drive the car. The car is sampled here every REC_EVERY s and the samples are
// kept till the next recording; the state carries those the bridge has not said it has (recHave), REC_CHUNK at a time,
// so neither the state's rate nor a slow link loses any.
std::atomic<int> g_recPresses{0};
struct Recording {
  bool on = false;
  int want = -1;  // the record command's: 1 start, 0 stop
  double t0 = 0;
  float m = 0;  // driven so far
  Vector3 last{};
  std::string say;  // why it stopped short or would not start, shown for a moment
  double sayUntil = 0;
  int id = 0;  // recordings started
  std::vector<std::array<float, 6>> pts;  // x, y, z, heading, speed, s since the start
  double nextPt = 0;
  size_t have = 0;  // samples the bridge has
} g_rec;
constexpr double REC_EVERY = 0.1;
constexpr size_t REC_CHUNK = 100;
constexpr float REC_MIN_M = 10.0f;   // a shorter drive is dropped without a note
constexpr float REC_JUMP_M = 30.0f;  // a step this long in a frame is the car set down elsewhere, not driven

void StepRecord(Vehicle v, double now) {
  int presses = g_recPresses.exchange(0);
  bool want = g_rec.want >= 0 ? g_rec.want == 1 : (presses % 2 ? !g_rec.on : g_rec.on);
  g_rec.want = -1;
  bool driven = g_ctl.wasLive || g_ai.on;
  if (want && !g_rec.on) {
    std::string no = !v ? "not on foot" : driven ? "not while the map driver drives" : g_typing || g_markPending ? "not while a note is asked for" : "";
    if (!no.empty()) {
      g_rec.say = "REC: " + no, g_rec.sayUntil = now + 3.0;
      Log("record: refused, " + no);
      return;
    }
    g_rec.on = true, g_rec.t0 = g_rec.nextPt = now, g_rec.m = 0, g_rec.last = g_m.pos;
    g_rec.id++, g_rec.pts.clear(), g_rec.have = 0;
    Log("record: on at " + Vec(g_m.pos));
  } else if (g_rec.on && (!want || driven || !v)) {
    g_rec.on = false;
    if (v) g_rec.pts.push_back({g_m.pos.x, g_m.pos.y, g_m.pos.z, g_m.heading, g_m.v, static_cast<float>(now - g_rec.t0)});
    bool keep = g_rec.m >= REC_MIN_M;
    Log("record: off after " + Num(now - g_rec.t0) + " s and " + Num(g_rec.m) + " m" +
        (driven ? ", the map driver took the car" : !v ? ", out of the car" : "") + (keep ? "" : ": too short, dropped"));
    if (keep) g_driveNote = true, g_markAsk++;
    else g_rec.say = "REC: under 10 m, dropped", g_rec.sayUntil = now + 3.0;
  }
  if (g_rec.on) {
    float step = std::hypot(g_m.pos.x - g_rec.last.x, g_m.pos.y - g_rec.last.y, g_m.pos.z - g_rec.last.z);
    if (step < REC_JUMP_M) g_rec.m += step;
    g_rec.last = g_m.pos;
    if (now >= g_rec.nextPt) {
      g_rec.pts.push_back({g_m.pos.x, g_m.pos.y, g_m.pos.z, g_m.heading, g_m.v, static_cast<float>(now - g_rec.t0)});
      g_rec.nextPt = std::max(g_rec.nextPt + REC_EVERY, now);
    }
  }
}

std::string RecState(double now) {
  std::string out = std::string(",\"recording\":") + (g_rec.on ? "true" : "false") + ",\"recT\":" + Num(g_rec.on ? now - g_rec.t0 : 0) +
                    ",\"recM\":" + Num(g_rec.m) + ",\"recId\":" + std::to_string(g_rec.id) + ",\"recN\":" + std::to_string(g_rec.pts.size()) +
                    ",\"recFrom\":" + std::to_string(g_rec.have) + ",\"recPts\":[";
  char buf[96];
  for (size_t i = g_rec.have; i < std::min(g_rec.pts.size(), g_rec.have + REC_CHUNK); i++) {
    const auto &q = g_rec.pts[i];
    snprintf(buf, sizeof(buf), "%s[%.2f,%.2f,%.2f,%.1f,%.2f,%.2f]", i > g_rec.have ? "," : "", q[0], q[1], q[2], q[3], q[4], q[5]);
    out += buf;
  }
  return out + "]";
}

// "REC" with the time and distance so far, at the top right under the free camera's lines
void DrawRecord(double now) {
  if (g_rec.on) {
    int s = static_cast<int>(now - g_rec.t0);
    char buf[48];
    snprintf(buf, sizeof(buf), "REC  %d:%02d  %.0f m", s / 60, s % 60, g_rec.m);
    DrawText(buf, 0.985f, 0.085f, 0.6f, 255, 60, 60);
  } else if (g_typing && g_markDrive) {
    DrawText("The drive's note: Enter keeps the drive, Esc drops it", 0.985f, 0.085f, 0.45f, 255, 120, 120);
  } else if (now < g_rec.sayUntil) {
    DrawText(g_rec.say, 0.985f, 0.085f, 0.45f, 255, 120, 120);
  }
}

// The map page's flags (flags command), each a pillar in its state's colour with its number and note above it
struct Flag {
  float x, y, z;
  float heading, pitch;  // the way it was looked at from (deg), NAN for none: drawn as an arrow
  char kind;
  std::string label;
};
std::vector<Flag> g_flags;

void DrawFlags() {
  constexpr float TEXT_M = 150.0f;  // a flag's note is drawn this near the camera
  Vector3 cam = GET_FINAL_RENDERED_CAM_COORD();
  for (Flag &f : g_flags) {
    if (std::isnan(f.z)) {
      float z = 0;
      if (!GET_GROUND_Z_FOR_3D_COORD(f.x, f.y, 1000.0f, &z, FALSE, FALSE)) continue;
      f.z = z;
    }
    int r = 255, g = 59, b = 59;  // n: waiting
    if (f.kind == 'c') r = 31, g = 174, b = 69;  // maybe fixed
    else if (f.kind == 'o') r = 217, g = 138, b = 0;  // looked at, not fixed
    else if (f.kind == 'i') r = 138, g = 63, b = 224;  // saved for in-game testing
    bool aimed = !std::isnan(f.heading);
    float wide = aimed ? 0.15f : 0.5f;
    DRAW_MARKER(1, f.x, f.y, f.z, 0, 0, 0, 0, 0, 0, wide, wide, 9.0f, r, g, b, 190, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
    DRAW_MARKER(0, f.x, f.y, f.z + 10.5f, 0, 0, 0, 0, 0, 0, 2.0f, 2.0f, 2.0f, r, g, b, 230, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
    if (aimed) {  // a ball where it was seen from, and an arrow the way it was looked at
      float h = f.heading * 3.14159265f / 180, p = (std::isnan(f.pitch) ? 0.0f : f.pitch) * 3.14159265f / 180;
      float dx = -std::sin(h) * std::cos(p), dy = std::cos(h) * std::cos(p), dz = std::sin(p);
      constexpr float LEN = 6.0f, BARB = 1.4f;
      float ex = f.x + dx * LEN, ey = f.y + dy * LEN, ez = f.z + dz * LEN;
      DRAW_MARKER(28, f.x, f.y, f.z, 0, 0, 0, 0, 0, 0, 0.45f, 0.45f, 0.45f, r, g, b, 230, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
      for (float o : {-0.04f, 0.0f, 0.04f}) {
        DRAW_LINE(f.x, f.y, f.z + o, ex, ey, ez + o, r, g, b, 255);
        for (float side : {-0.45f, 0.45f}) {  // the head's two barbs, swung about the vertical
          float bh = h + 3.14159265f + side;
          DRAW_LINE(ex, ey, ez + o, ex - std::sin(bh) * BARB, ey + std::cos(bh) * BARB, ez - dz * BARB + o, r, g, b, 255);
        }
      }
    }
    if (std::hypot(f.x - cam.x, f.y - cam.y, f.z - cam.z) > TEXT_M) continue;
    SET_DRAW_ORIGIN(f.x, f.y, f.z + 13.0f, 0);
    std::stringstream lines(f.label);  // '|' between the label's lines
    std::string line;
    for (float y = 0; std::getline(lines, line, '|'); y += 0.027f) {
      SET_TEXT_FONT(4);
      SET_TEXT_SCALE(0.40f, 0.40f);
      SET_TEXT_COLOUR(255, 255, 255, 255);
      SET_TEXT_OUTLINE();
      SET_TEXT_WRAP(0.0f, 1.0f);
      SET_TEXT_JUSTIFICATION(0);
      BEGIN_TEXT_COMMAND_DISPLAY_TEXT("STRING");
      ADD_TEXT_COMPONENT_SUBSTRING_PLAYER_NAME(line.substr(0, 90).c_str());
      END_TEXT_COMMAND_DISPLAY_TEXT(0.0f, y, 0);
    }
    CLEAR_DRAW_ORIGIN();
  }
}

// *** map debug overlay, GPS route, GTA's directions ***

struct P3 {
  float x, y, z;
};

struct DebugLine {
  char kind;  // gta5_overlay.py's: e edge, d/w lane divider (dashed/solid), c/y centre line (solid/dashed), p parking
              // lane's edge, l/s/k stop line (light/sign/give way), x crossing, j junction, L/T/R lane arrow (left,
              // through, right), t a taper's lane, q lane count flag, r/b route (ahead/behind), n nav's lane plan,
              // m next turn, g where its signal comes on
  std::vector<P3> pts;
  std::vector<uint8_t> need;  // points the ground cache didn't have, for GroundStep
  int pending = 0;
};

// The map around the car from the bridge, drawn into the world every player frame while on (debug command, key_debug)
struct DebugOverlay {
  bool on = false, force = false;
  bool keyOff = false;  // turned off by the key, not by a command
  bool ground = true;   // strips on the game's ground under each point (else at the map's heights)
  bool thin = false;    // 1-px lines as before the strips
  bool casing = true;   // white and yellow strips edged dark
  std::string layers = "edsjrnmaxptqz";  // layer letters (DebugLayer); f fills junction areas
  std::string fullLayers = layers;       // the debug key's full level; its path level is the route alone
  std::string legend;                    // "k:what;k:what": a line of text for each, in kind k's colour, above the status line
  int level = 0;                         // the debug key's: 0 off, 1 the driver's plan, 2 and the route, 3 every layer
  int kept = -1;                         // the level the key last chose, kept over a core reload (debug_level.txt; -1 none)
  float lift = 0.05f;   // m above the ground, added to each kind's own (and DIST_LIFT's)
  float width = 1.0f;   // every kind's width scaled
  float alpha = 1.0f;   // every strip's opacity scaled: under 1, the road shows through the lines
  float layerWidth[128];  // and each layer's, by its letter
  float dist = 120.0f;  // m from the camera drawn
  float grow = 0.0f;    // m from the camera strips widen beyond, to keep about as many pixels wide; 0: never
  int sides = 1;        // 1: each triangle wound to face up (seen from above); 2: both windings; flip: down only
  bool flip = false;
  int maxPolys = 16000;  // draw calls per frame
  int probes = 100;      // ground probes per frame
  std::vector<DebugLine> lines;
  int vertices = 0;
  int grounded = 0, offGround = 0;    // points put on the ground, and left at the map's height (no ground near it)
  int polys = 0;                      // drawn last frame
  bool recording = false;  // the bridge is recording: drawn only when forced
  double t = -1e9;         // when the lines came
  double took = 0, tookMax = 0, tookT = 0;  // s drawing took since tookT, over `draws` frames
  int draws = 0;
  double drawMs = 0, drawMaxMs = 0;  // ms a frame, mean and most, over the last 2 s
  DebugOverlay() { std::fill(std::begin(layerWidth), std::end(layerWidth), 1.0f); }
} g_debug;
// The map driver's plan for the next few seconds (drive.py plan_line): a thin line of its own, sent ten times a second
// apart from the overlay (worked out again every half second), and dropped when it stops coming.
struct PlanLine {
  std::vector<std::pair<char, std::vector<P3>>> lines;  // each in its kind's style: V forwards, v backwards
  std::vector<std::vector<float>> mapZ;                  // each line's heights as the driver sent them, before the ground probe
  std::vector<P3> way;                                   // the line ahead the car would follow, however short the plan (not drawn: the rays')
  std::vector<float> wayZ;                               // and its heights as sent
  uint32_t selectedLight = 0;
  float lightX = 0, lightY = 0;
  bool lightFilter = false;
  double t = -1e9;
} g_plan;
constexpr double PLAN_STALE = 0.6;
// what the driver made of the rays' hits, for the overlay's rays view (DrawRays): markers by kind (T a thing counted, L a
// lip, S a face along the way, A what the way round is chosen against) and the way round in words; and every thing near
// its way with how it treats it (drive.py's drivable view: a letter, RAY_TREATS), labelled where it stands
struct RayDbg {
  std::vector<std::pair<char, std::vector<P3>>> marks;
  std::vector<std::pair<P3, char>> obs;
  std::string txt;
  double t = -1e9;
} g_rayDbg;
void DrawRays(double now);

// the plan forwards drawn from the middle of the vehicle where it is this frame: laid from where it was when the driver
// last sent it, from a point that on a long vehicle, or as the vehicle moved on since, lay off its middle or behind it.
// The middle sits as far below the first point on as the vehicle's pitch puts it: level with that point's ground, the
// strip ran up through the cabin on a steep climb
std::vector<P3> PinnedPlan(const std::vector<P3> &pts) {
  float h = g_m.heading * static_cast<float>(DEG), fx = -std::sin(h), fy = std::cos(h);
  P3 mid{g_m.pos.x + fx * g_veh.midY, g_m.pos.y + fy * g_veh.midY, pts[0].z};
  std::vector<P3> out{mid};
  for (const P3 &p : pts)
    if ((p.x - mid.x) * fx + (p.y - mid.y) * fy > 0.5f) out.push_back(p);
  if (out.size() < 2) return pts;
  const P3 &a = out[1];
  out[0].z = a.z - ((a.x - mid.x) * fx + (a.y - mid.y) * fy) * std::tan(std::clamp(g_m.grade, -1.2f, 1.2f));
  return out;
}
std::atomic<int> g_debugPresses{0};

// the debug key's level (DebugOverlay::level) put in force: on, and the layers it shows
void DebugLevel(int level) {
  g_debug.level = level;
  g_debug.on = level > 0;
  g_debug.keyOff = level == 0;
  g_debug.layers = level == 1 || level == 4 ? "V" : level == 2 ? "rPCKDV" : g_debug.fullLayers;
  g_debug.lines.clear(), g_debug.vertices = 0;  // the bridge sends the new level's lines
}

// the level the key chose, kept in debug_level.txt beside gta5op.ini: a reloaded core and the driver's debug command
// when it connects take it up again, rather than every layer
std::wstring DebugLevelPath() { return g_dir + L"\\debug_level.txt"; }
constexpr double DEBUG_STALE = 3.0;  // s without new lines: the bridge stopped sending them
constexpr float DEBUG_DENSE = 3.0f;  // m at most between a strip's points, so it follows the ground between them
constexpr float PROBE_ABOVE = 2.0f, PROBE_MAX_DZ = 2.5f;  // m above a point the ground is looked for from, and kept within
constexpr float GROW_MAX = 4.0f;  // times its width a strip widens to at most
// m more lift per m from the player: further off, the depth buffer and the game's jittered anti-aliasing can't tell a
// strip a few cm over the road from the road, and it flickers in and out
constexpr float DIST_LIFT = 0.001f;

char DebugLayer(char kind) {
  switch (kind) {
    case 'l': case 'k': return 's';
    case 'b': return 'r';
    case 'v': return 'V';
    case 'g': return 'm';
    case 'w': case 'c': case 'y': return 'd';
    case 'L': case 'T': case 'R': return 'a';
    case 'Z': return 'z';
    default: return kind;
  }
}

// Each kind's look: colour, width (m), dash and gap (m; 0: solid), and lift (m) over the ground, a step apart for each
// kind (and its casing half a step under it) so kinds that overlap, as a kerb along a junction's outline, never share a
// depth and fight. Lane lines, centre lines, stop lines, crossings and arrows' turns as the map view (map/view.html) colours
// them; kerbs green, which shows against both the asphalt and the white paint.
struct KindStyle {
  char kind;
  int r, g, b, a;
  float width, on, off, lift;
};
constexpr KindStyle STYLES[] = {
    {'e', 40, 230, 90, 235, 0.35f, 0, 0, 0.060f},       // kerb
    {'U', 31, 154, 69, 235, 0.35f, 0, 0, 0.060f},       // the patch map's lane under a deck: its darker green
    {'P', 255, 46, 136, 255, 1.10f, 0, 0, 0.200f},      // the route made on the map page, its pink
    {'S', 53, 224, 255, 240, 0.35f, 0, 0, 0.180f},      // the patch map's split: a lane opening off another
    {'M', 255, 95, 210, 240, 0.35f, 0, 0, 0.180f},      // and its merge
    {'o', 53, 224, 255, 240, 0.35f, 0, 0, 0.180f},      // a ball where a split starts
    {'O', 255, 95, 210, 240, 0.35f, 0, 0, 0.180f},      // and where a merge has merged
    {'d', 245, 245, 245, 235, 0.20f, 3, 6, 0.090f},     // lane line, dashed
    {'w', 245, 245, 245, 235, 0.20f, 0, 0, 0.090f},     // lane line, solid
    {'y', 242, 194, 0, 235, 0.20f, 3, 6, 0.105f},       // centre line, dashed
    {'c', 242, 194, 0, 235, 0.20f, 0, 0, 0.105f},       // centre line or a median's edge, solid
    {'p', 175, 120, 255, 220, 0.15f, 1, 1, 0.075f},     // a parking lane's edge along the lanes
    {'l', 255, 50, 50, 235, 0.60f, 0, 0, 0.120f},       // stop line at lights
    {'s', 255, 140, 0, 235, 0.60f, 0, 0, 0.120f},       // stop line at a stop sign
    {'k', 255, 140, 0, 235, 0.45f, 0.6f, 0.6f, 0.120f}, // give way line
    {'x', 235, 235, 235, 120, 3.0f, 0.5f, 0.6f, 0.015f},// crossing, its stripes
    {'j', 40, 110, 255, 235, 0.15f, 0, 0, 0.045f},      // junction area's outline
    {'L', 77, 163, 255, 240, 0.30f, 0, 0, 0.135f},      // lane arrow turning left
    {'T', 235, 235, 235, 240, 0.30f, 0, 0, 0.135f},     // through
    {'R', 255, 169, 64, 240, 0.30f, 0, 0, 0.135f},      // right
    {'t', 0, 220, 255, 110, 1.20f, 0, 0, 0.030f},       // the middle of a lane opening or closing along a taper
    {'r', 150, 90, 255, 110, 1.75f, 0, 0, 0.0f},       // route ahead, the purple-blue of the game's GPS route
    {'b', 75, 45, 140, 100, 1.75f, 0, 0, 0.0f},        // route behind
    {'n', 255, 255, 255, 235, 0.25f, 2, 1.5f, 0.150f},  // nav's lane plan, over the route
    {'z', 255, 170, 0, 90, 0.20f, 0, 0, 0.165f},        // a blind-spot zone's outline, clear
    {'Z', 255, 40, 20, 110, 2.40f, 0, 0, 0.165f},       // an occupied blind-spot zone, filled down its middle
    {'C', 120, 225, 255, 200, 0.30f, 2, 2, 0.210f},     // the route's corridor: the outer edges of the lanes it may use
    {'K', 255, 150, 40, 210, 0.30f, 2, 2, 0.215f},      // a lane in it that peels off: its edges, up to its deadline
    {'D', 255, 60, 40, 235, 0.60f, 0, 0, 0.220f},       // that deadline, a bar across the lane
    {'V', 30, 110, 255, 205, 1.10f, 0, 0, 0.260f},      // the map driver's plan: where it means to be over the next seconds
    {'v', 255, 150, 20, 205, 1.10f, 0, 0, 0.260f},      // and where it means to go backwards
};
constexpr KindStyle OTHER_STYLE = {'?', 255, 255, 255, 235, 0.2f, 0, 0, 0.03f};

const KindStyle &StyleOf(char kind) {
  for (const KindStyle &s : STYLES)
    if (s.kind == kind) return s;
  return OTHER_STYLE;
}

// the colour of the kinds drawn as markers
void DebugColour(char kind, int &r, int &g, int &b) {
  switch (kind) {
    case 'm': r = 255, g = 255, b = 255; break;
    case 'g': r = 255, g = 190, b = 0; break;
    case 'q': r = 255, g = 0, b = 255; break;
    default: {
      const KindStyle &s = StyleOf(kind);
      r = s.r, g = s.g, b = s.b;
    }
  }
}

bool IsMarker(char kind) { return kind == 'm' || kind == 'g' || kind == 'q'; }

// Where the overlay is drawn from (its distance limit, widening and order): the player. Not the rendered camera, which
// on the player's frames can still be openpilot's from the frame before (interleaving), so strips' widths and the
// distance limit jumped between frames: flicker with the car standing still.
P3 DebugOrigin() {
  Vector3 p = GET_ENTITY_COORDS(PLAYER_PED_ID(), TRUE);
  return {p.x, p.y, p.z};
}

// points added along a strip's line no more than DEBUG_DENSE m apart (heights along it), so it can follow the ground
void Densify(DebugLine &l) {
  if (IsMarker(l.kind) || l.pts.size() < 2) return;
  std::vector<P3> out;
  out.reserve(l.pts.size() * 2);
  out.push_back(l.pts[0]);
  for (size_t i = 1; i < l.pts.size(); i++) {
    const P3 &a = l.pts[i - 1], &c = l.pts[i];
    float len = std::hypot(c.x - a.x, c.y - a.y);
    int n = std::isfinite(len) ? std::min(static_cast<int>(std::ceil(len / DEBUG_DENSE)), 400) : 1;
    for (int k = 1; k < n; k++) {
      float t = float(k) / n;
      out.push_back({a.x + (c.x - a.x) * t, a.y + (c.y - a.y) * t, a.z + (c.z - a.z) * t});
    }
    out.push_back(c);
  }
  l.pts.swap(out);
}

// The game's ground under points, kept by where they are (to the decimetre, and their height to 2 m): the bridge sends
// the same points again with each message. No ground found is kept a while, then looked for again (it may not have
// streamed in yet).
struct GroundHit {
  float z;  // the ground the probe found under the point; NaN: none
  double t;
};
std::unordered_map<uint64_t, GroundHit> g_ground;
constexpr double GROUND_RETRY = 5.0;  // s
constexpr size_t GROUND_KEEP = 300000;

uint64_t GroundKey(const P3 &p) {
  auto q = [](float v) { return uint64_t(std::llround(v) & 0x1FFFFF); };
  return (q(p.x * 10) << 42) | (q(p.y * 10) << 21) | q(p.z * 0.5f);
}

// Douglas-Peucker in 3D: the points of a line on the ground that its strip needs, the rest (Densify's, where the ground
// is flat and the line straight) dropped, for fewer draw calls
constexpr float GROUND_SIMPLIFY = 0.03f;  // m a dropped point may be off the line
void SimplifyLine(std::vector<P3> &pts) {
  size_t n = pts.size();
  if (n <= 2) return;
  std::vector<uint8_t> keep(n, 0);
  keep[0] = keep[n - 1] = 1;
  std::vector<std::pair<size_t, size_t>> stack{{0, n - 1}};
  while (!stack.empty()) {
    auto [i, j] = stack.back();
    stack.pop_back();
    if (j <= i + 1) continue;
    const P3 &a = pts[i], &b = pts[j];
    float abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z, ab2 = abx * abx + aby * aby + abz * abz;
    size_t worstAt = i;
    float worst = -1;
    for (size_t k = i + 1; k < j; k++) {
      float px = pts[k].x - a.x, py = pts[k].y - a.y, pz = pts[k].z - a.z;
      float t = ab2 > 1e-12f ? std::clamp((px * abx + py * aby + pz * abz) / ab2, 0.0f, 1.0f) : 0.0f;
      float dx = px - t * abx, dy = py - t * aby, dz = pz - t * abz, d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > worst) worst = d2, worstAt = k;
    }
    if (worst > GROUND_SIMPLIFY * GROUND_SIMPLIFY) {
      keep[worstAt] = 1;
      stack.push_back({i, worstAt});
      stack.push_back({worstAt, j});
    }
  }
  size_t m = 0;
  for (size_t k = 0; k < n; k++)
    if (keep[k]) pts[m++] = pts[k];
  pts.resize(m);
}

// A point's ground from the cache: true with z set (NaN: none near, left at the map's height), false if it needs a probe
bool GroundCached(const P3 &p, double now, float &z) {
  auto it = g_ground.find(GroundKey(p));
  if (it == g_ground.end() || (!std::isfinite(it->second.z) && now - it->second.t > GROUND_RETRY)) return false;
  z = it->second.z;
  return true;
}

// Whether a point of a kind goes onto the ground found under it: within PROBE_MAX_DZ of its height, else it's some
// other surface. The route and the plan may also drop down to ROUTE_MAX_DROP: where their heights miss a dip they would float.
constexpr float ROUTE_MAX_DROP = 8.0f;
bool OnGround(char kind, float z, float ground) {
  if (!std::isfinite(ground)) return false;
  if (std::fabs(ground - z) < PROBE_MAX_DZ) return true;
  return std::strchr("rbnVv", kind) && ground < z && z - ground < ROUTE_MAX_DROP;
}

// Puts a new message's points on the ground they had before (the bridge sends the same points again every 0.1 s), so
// no frame draws a line half at the map's heights; the points never probed are left for GroundStep. A line is
// simplified once all its points are settled.
void GroundFromCache(DebugOverlay &d, double now) {
  if (g_ground.size() > GROUND_KEEP) g_ground.clear();
  d.grounded = d.offGround = 0;
  for (DebugLine &l : d.lines) {
    l.pending = 0;
    l.need.assign(l.pts.size(), 0);
    if (l.kind == 'm' || l.kind == 'g') continue;
    for (size_t i = 0; i < l.pts.size(); i++) {
      float z;
      if (!GroundCached(l.pts[i], now, z)) {
        l.need[i] = 1, l.pending++;
        continue;
      }
      if (OnGround(l.kind, l.pts[i].z, z)) l.pts[i].z = z, d.grounded++;
      else d.offGround++;
    }
    if (!l.pending && !IsMarker(l.kind)) SimplifyLine(l.pts);
  }
}

// Probes the ground under the points the cache doesn't have, up to probes a frame, nearest lines first; a line is
// simplified (the points it doesn't need on the ground dropped) once all its points are settled
void GroundStep(DebugOverlay &d, double now) {
  int probes = 0;
  for (DebugLine &l : d.lines) {
    if (!l.pending) continue;
    for (size_t i = 0; i < l.pts.size() && l.pending; i++) {
      if (!l.need[i]) continue;
      if (probes >= d.probes) return;
      P3 &p = l.pts[i];
      float z = 0;
      if (!GroundCached(p, now, z)) {  // another line's point may have put it there meanwhile
        probes++;
        if (!GET_GROUND_Z_FOR_3D_COORD(p.x, p.y, p.z + PROBE_ABOVE, &z, FALSE, FALSE)) z = NAN;
        g_ground.insert_or_assign(GroundKey(p), GroundHit{z, now});
      }
      if (OnGround(l.kind, p.z, z)) p.z = z, d.grounded++;
      else d.offGround++;
      l.need[i] = 0, l.pending--;
    }
    if (!l.pending && !IsMarker(l.kind)) SimplifyLine(l.pts);
  }
}

// The lines nearest the car first (markers and the route before all), in 5 m steps, the bridge's order within each:
// the same order every frame, so a capped frame always leaves out the same, furthest pieces
void SortByDistance(std::vector<DebugLine> &lines, float x, float y) {
  std::vector<std::pair<float, size_t>> key(lines.size());
  for (size_t k = 0; k < lines.size(); k++) {
    const DebugLine &l = lines[k];
    float best = 1e9f;
    for (const P3 &p : l.pts) best = std::min(best, std::hypot(p.x - x, p.y - y));
    bool first = IsMarker(l.kind) || l.kind == 'r' || l.kind == 'b' || l.kind == 'n';
    key[k] = {first ? -1.0f : std::floor(best / 5.0f), k};
  }
  std::stable_sort(key.begin(), key.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  std::vector<DebugLine> out;
  out.reserve(lines.size());
  for (auto &[_, k] : key) out.push_back(std::move(lines[k]));
  lines.swap(out);
}

// gta5_overlay.py's polylines: a kind letter, then decimetres (or `step` m) from the origin, each point after the first
// as the change from the one before; polylines separated by ';'. Densified only for the ground: at the map's heights
// the points between would lie on the same straight segment, and cost draw calls.
void ParseDebugGeo(const std::string &s, float ox, float oy, float oz, float step, bool densify, std::vector<DebugLine> &out, int &vertices) {
  out.clear();
  vertices = 0;
  const char *c = s.c_str(), *end = c + s.size();
  while (c < end) {
    DebugLine line{*c++, {}};
    long acc[3] = {0, 0, 0};
    for (int n = 0; c < end && *c != ';'; n++) {
      char *next = nullptr;
      long v = strtol(c, &next, 10);
      if (next == c) break;
      c = next;
      acc[n % 3] += v;
      if (n % 3 == 2) line.pts.push_back({ox + acc[0] * step, oy + acc[1] * step, oz + acc[2] * step});
      if (c < end && *c == ',') c++;
    }
    while (c < end && *c != ';') c++;
    if (c < end) c++;
    vertices += static_cast<int>(line.pts.size());
    if (!line.pts.empty()) {
      if (densify) Densify(line);
      out.push_back(std::move(line));
    }
  }
}

// A triangle as DRAW_POLY draws it, which shows from one side only: in both windings, or (sides 1) the one flip picks.
// Returns the draw calls used.
int DrawTri(const P3 &a, const P3 &b, const P3 &c, int r, int g, int bl, int alpha) {
  const DebugOverlay &d = g_debug;
  if (d.sides >= 2 || !d.flip) DRAW_POLY(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z, r, g, bl, alpha);
  if (d.sides >= 2 || d.flip) DRAW_POLY(a.x, a.y, a.z, c.x, c.y, c.z, b.x, b.y, b.z, r, g, bl, alpha);
  return d.sides >= 2 ? 2 : 1;
}

// where the strips are seen from: the camera (in plan), how far they're drawn, and from where they widen
struct DebugView {
  float x, y, dist, grow;
};

// How much wider (and higher) a strip is drawn at a point, to keep about the pixels it has at grow m from the camera
// further off (a 0.2 m line is a pixel or two wide at 100 m) and stay above the ground there; and the point's distance.
float Grow(const DebugView &v, const P3 &p, float &dist) {
  dist = std::hypot(p.x - v.x, p.y - v.y);
  return v.grow > 0 ? std::clamp(dist / v.grow, 1.0f, GROW_MAX) : 1.0f;
}

// A strip `width` m wide lying along a polyline, `lift` m above it, both scaled by Grow; solid ones mitred at their
// corners, dashed ones in dashes of the style's on m and off m gaps along the whole line. Dashes go by their index
// along it, so every pass of the inner loop moves on a dash (a float phase stepped by what's left of a dash can stop
// moving at rounding, which hung the game's script thread). Segments with both ends beyond the view's distance are left
// out. With inner (0-1), only its edges are drawn, from inner of the half width out, in colour rgba: a casing round a
// narrower strip drawn alone, which keeps the two from fighting for the same pixels. Returns the draw calls used.
int DrawStrip(const std::vector<P3> &pts, const KindStyle &s, float width, float lift, const DebugView &v, int budget,
              const int *rgba = nullptr, float inner = 0) {
  size_t n = pts.size();
  if (n < 2) return 0;
  static std::vector<float> half, up, dist;
  static std::vector<P3> nrm, mitre;  // each segment's unit normal to its right (z: its length, 0 if degenerate), each point's mitre
  half.resize(n), up.resize(n), dist.resize(n), nrm.resize(n), mitre.resize(n);
  for (size_t i = 0; i < n; i++) {
    float g = Grow(v, pts[i], dist[i]);
    half[i] = 0.5f * width * g, up[i] = lift * g + DIST_LIFT * dist[i];
  }
  nrm[0] = {0, 0, 0};
  for (size_t i = 1; i < n; i++) {
    float dx = pts[i].x - pts[i - 1].x, dy = pts[i].y - pts[i - 1].y, len = std::hypot(dx, dy);
    nrm[i] = len > 1e-3f && len < 1e4f ? P3{dy / len, -dx / len, len} : P3{0, 0, 0};  // also NaN
  }
  int used = 0, per = (g_debug.sides >= 2 ? 4 : 2) * (inner > 0 ? 2 : 1);
  auto out = [&](size_t i) { return dist[i] > v.dist; };
  const int cr = rgba ? rgba[0] : s.r, cg = rgba ? rgba[1] : s.g, cb = rgba ? rgba[2] : s.b, ca = static_cast<int>((rgba ? rgba[3] : s.a) * g_debug.alpha);
  // a piece of the strip from end 0 to end 1 (corner(end, side), side -1 its left edge to 1 its right), whole or its edges
  auto piece = [&](auto corner) {
    auto quad = [&](float lo, float hi) {
      P3 a0 = corner(0, lo), a1 = corner(0, hi), c1 = corner(1, hi), c0 = corner(1, lo);
      used += DrawTri(a0, a1, c1, cr, cg, cb, ca);
      used += DrawTri(a0, c1, c0, cr, cg, cb, ca);
    };
    if (inner > 0) quad(-1, -inner), quad(inner, 1);
    else quad(-1, 1);
  };
  if (s.on <= 0) {
    for (size_t i = 0; i < n; i++) {
      P3 a = nrm[i], b = i + 1 < n ? nrm[i + 1] : nrm[i];
      if (a.z == 0) a = b;
      if (b.z == 0) b = a;
      float mx = a.x + b.x, my = a.y + b.y, ml = std::hypot(mx, my);
      if (!(ml > 1e-3f)) {
        mitre[i] = {b.x, b.y, 0};
        continue;
      }
      mx /= ml, my /= ml;
      float c = std::max(mx * b.x + my * b.y, 0.5f);  // a mitre no longer than twice the half width
      mitre[i] = {mx / c, my / c, 0};
    }
    auto at = [&](size_t i, float side) { return P3{pts[i].x + side * mitre[i].x * half[i], pts[i].y + side * mitre[i].y * half[i], pts[i].z + up[i]}; };
    for (size_t i = 1; i < n && used + per <= budget; i++) {
      if (nrm[i].z == 0 || (out(i - 1) && out(i))) continue;
      piece([&](int end, float side) { return at(i - 1 + end, side); });
    }
    return used;
  }
  const double period = double(s.on) + s.off;
  double base = 0;  // m along the line to the segment's start
  for (size_t i = 1; i < n && used + per <= budget; i++) {
    double len = nrm[i].z;
    if (len == 0) continue;
    if (out(i - 1) && out(i)) {
      base += len;
      continue;
    }
    const P3 &a = pts[i - 1], &c = pts[i];
    auto at = [&](double t, float side) {
      float h = float(half[i - 1] + (half[i] - half[i - 1]) * t), u = float(up[i - 1] + (up[i] - up[i - 1]) * t);
      return P3{float(a.x + (c.x - a.x) * t) + side * nrm[i].x * h, float(a.y + (c.y - a.y) * t) + side * nrm[i].y * h, float(a.z + (c.z - a.z) * t) + u};
    };
    for (long k = long(std::floor(base / period)), last = long(std::floor((base + len) / period)); k <= last && used + per <= budget; k++) {
      double t0 = std::max(0.0, (k * period - base) / len), t1 = std::min(1.0, (k * period + s.on - base) / len);
      if (t1 - t0 < 1e-4) continue;
      piece([&](int end, float side) { return at(end ? t1 : t0, side); });
    }
    base += len;
  }
  return used;
}

// thin=1: a 1-px line in DASH_ON m dashes with DASH_OFF m gaps; returns the draw calls used
constexpr float DASH_ON = 2.0f, DASH_OFF = 1.5f;
// Dashes by their index along the whole line, so every pass of the inner loop moves on a dash (a float phase stepped
// by what's left of a dash can stop moving at rounding, which hung the game's script thread).
int DrawDashed(const std::vector<P3> &pts, float lift, int r, int g, int b, int budget) {
  constexpr double PERIOD = DASH_ON + DASH_OFF;
  int used = 0;
  double base = 0;  // m along the line to the segment's start
  for (size_t i = 1; i < pts.size() && used < budget; i++) {
    const P3 &a = pts[i - 1], &c = pts[i];
    double len = std::hypot(double(c.x) - a.x, double(c.y) - a.y);
    if (!(len > 1e-3) || !(len < 1e4)) {  // also NaN
      base += std::isfinite(len) ? len : 0;
      continue;
    }
    for (long k = long(std::floor(base / PERIOD)), last = long(std::floor((base + len) / PERIOD)); k <= last && used < budget; k++) {
      double t0 = std::max(0.0, (k * PERIOD - base) / len), t1 = std::min(1.0, (k * PERIOD + DASH_ON - base) / len);
      if (t1 - t0 < 1e-4) continue;
      DRAW_LINE(float(a.x + (c.x - a.x) * t0), float(a.y + (c.y - a.y) * t0), float(a.z + (c.z - a.z) * t0 + lift),
                float(a.x + (c.x - a.x) * t1), float(a.y + (c.y - a.y) * t1), float(a.z + (c.z - a.z) * t1 + lift), r, g, b, 255);
      used++;
    }
    base += len;
  }
  return used;
}

int DrawLampCandidates(const DebugView &view, float lift, int budget);
void DrawLampHeads(const DebugView &view, double now);

// Draws the bridge's lines on the player's frames: each kind as a strip of its own width and colour on the ground
// (DrawStrip, GroundStep), or with thin as 1-px lines, and the next turn and the lane count flags as markers.
void DrawDebug(double now) {
  DebugOverlay &d = g_debug;
  if (!d.on) return;
  bool stale = now - d.t > DEBUG_STALE, held = d.recording && !d.force;
  if (!stale && !held && d.ground && !d.thin) {
    double t0 = QpcSeconds();
    GroundStep(d, now);
    g_probeSum += QpcSeconds() - t0;
  }
  int probed = d.grounded + d.offGround;
  std::string status = "MAP DEBUG " + d.layers +
                       (stale  ? " (no map from the bridge)"
                        : held ? " (off while recording)"
                               : " " + std::to_string(d.vertices) + " pts " + std::to_string(d.polys) + " polys" +
                                     (d.ground && !d.thin && probed ? " " + std::to_string(100 * d.grounded / probed) + "% on ground" : ""));
  DrawText(status, 0.985f, 0.70f, 0.35f, 255, 255, 255);
  if (stale || held) {
    d.polys = g_debugPolys = 0;
    return;
  }
  if (d.level == 3) {  // the key's plan, route and rays levels show those alone
    std::stringstream entries(d.legend);
    std::string entry;
    // the last entry sits just over the status line, however many there are
    float y0 = 0.672f - 0.026f * (1 + static_cast<float>(std::count(d.legend.begin(), d.legend.end(), ';')));
    for (float y = y0; std::getline(entries, entry, ';'); y += 0.026f) {
      if (entry.size() < 3 || entry[1] != ':') continue;
      const KindStyle &k = StyleOf(entry[0]);
      DrawText(entry.substr(2, 60), 0.985f, y, 0.33f, k.r, k.g, k.b);
    }
  }
  auto has = [&](char layer) { return d.layers.find(layer) != std::string::npos; };
  bool fill = has('f');
  P3 at = DebugOrigin();
  DebugView view{at.x, at.y, d.dist, d.thin ? 0.0f : d.grow};
  int budget = d.maxPolys;
  float lift = d.lift;
  for (const DebugLine &l : d.lines) {
    int r, g, b;
    DebugColour(l.kind, r, g, b);
    const P3 &p0 = l.pts[0];
    if (l.kind == 'm' || l.kind == 'g') {
      if (!has('m')) continue;
      float top = l.kind == 'm' ? 6.0f : 3.5f;
      DRAW_LINE(p0.x, p0.y, p0.z + lift, p0.x, p0.y, p0.z + top, r, g, b, 255);
      if (l.kind == 'm')
        DRAW_MARKER(1, p0.x, p0.y, p0.z + lift, 0, 0, 0, 0, 0, 0, 1.5f, 1.5f, 1.2f, r, g, b, 140, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
      else
        DRAW_MARKER(0, p0.x, p0.y, p0.z + top, 0, 0, 0, 0, 0, 0, 1.0f, 1.0f, 1.0f, r, g, b, 200, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
      continue;
    }
    if (l.kind == 'q') {  // a post with a cone over it, to be seen from well off
      float dist = 0;
      Grow(view, p0, dist);
      if (!has('q') || dist > view.dist) continue;
      DRAW_MARKER(1, p0.x, p0.y, p0.z, 0, 0, 0, 0, 0, 0, 0.8f, 0.8f, 3.5f, r, g, b, 170, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
      DRAW_MARKER(0, p0.x, p0.y, p0.z + 4.5f, 0, 0, 0, 0, 0, 0, 1.2f, 1.2f, 1.2f, r, g, b, 220, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
      continue;
    }
    if (l.kind == 'o' || l.kind == 'O') {
      float dist = 0;
      Grow(view, p0, dist);
      if (!has(l.kind) || dist > view.dist) continue;
      DRAW_MARKER(28, p0.x, p0.y, p0.z + lift + 0.3f, 0, 0, 0, 0, 0, 0, 0.55f, 0.55f, 0.55f, r, g, b, 230, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
      continue;
    }
    if (l.kind == 'j' && fill && l.pts.size() >= 4) {
      // a fan from the first corner of the area's outline
      float up = 0.0075f + lift;  // under the outlines and lines, over the route
      P3 o{p0.x, p0.y, p0.z + up};
      for (size_t i = 2; i + 1 < l.pts.size() && budget >= 2; i++) {
        const P3 &a = l.pts[i - 1], &c = l.pts[i];
        budget -= DrawTri(o, {a.x, a.y, a.z + up}, {c.x, c.y, c.z + up}, r, g, b, 50);
      }
    }
    char layer = DebugLayer(l.kind);
    if (!has(layer)) continue;
    const KindStyle &s = StyleOf(l.kind);
    if (d.thin && l.kind != 'r' && l.kind != 'b') {
      if (s.on > 0) {
        budget -= DrawDashed(l.pts, l.kind == 'n' ? lift + 0.15f : lift, r, g, b, budget);
        continue;
      }
      for (size_t i = 1; i < l.pts.size() && budget > 0; i++, budget--) {
        const P3 &a = l.pts[i - 1], &c = l.pts[i];
        DRAW_LINE(a.x, a.y, a.z + lift, c.x, c.y, c.z + lift, r, g, b, 255);
      }
      continue;
    }
    float width = s.width * d.width * d.layerWidth[layer & 127];
    if (d.casing && std::strchr("dwycT", l.kind)) {
      // white and yellow lie on paint of their colour: a dark edge tells ours from the game's
      static constexpr int CASING_RGBA[4] = {10, 10, 10, 190};
      constexpr float CASING = 0.05f;  // m each side
      budget -= DrawStrip(l.pts, s, width + 2 * CASING, s.lift + lift - 0.0075f, view, budget, CASING_RGBA, width / (width + 2 * CASING));
    }
    budget -= DrawStrip(l.pts, s, width, s.lift + lift, view, budget);
  }
  if (has('V') && now - g_plan.t < PLAN_STALE) {
    float translucent = d.alpha;
    d.alpha = 1.0f;  // the plan at its own alpha, over the more translucent rest
    for (const auto &[kind, pts] : g_plan.lines) {
      const KindStyle &s = StyleOf(kind);
      budget -= DrawStrip(kind == 'V' && g_veh.handle ? PinnedPlan(pts) : pts, s, s.width * d.width, s.lift + lift, view, budget);
    }
    d.alpha = translucent;
  }
  if (has('V')) {
    budget -= DrawLampCandidates(view, lift, budget);
    DrawLampHeads(view, now);
  }
  if (d.level == 4) DrawRays(now);
  d.polys = g_debugPolys = d.maxPolys - budget;
}

// the debug message's widths: "e:2,d:1.5" scales those layers' widths, the rest back to 1
void ParseLayerWidths(const std::string &s) {
  std::fill(std::begin(g_debug.layerWidth), std::end(g_debug.layerWidth), 1.0f);
  for (size_t i = 0; i + 2 < s.size(); i++) {
    if (s[i + 1] != ':') continue;
    float v = std::strtof(s.c_str() + i + 2, nullptr);
    if (v > 0) g_debug.layerWidth[s[i] & 127] = std::min(v, 20.0f);
  }
}

std::string DebugState(double now) {
  const DebugOverlay &d = g_debug;
  return "\"debug\":{\"on\":" + std::string(d.on ? "true" : "false") + ",\"layers\":\"" + d.layers + "\",\"force\":" + (d.force ? "true" : "false") +
         ",\"ground\":" + (d.ground ? "true" : "false") + ",\"thin\":" + (d.thin ? "true" : "false") + ",\"width\":" + Num(d.width) +
         ",\"dist\":" + Num(d.dist) + ",\"grow\":" + Num(d.grow) + ",\"sides\":" + std::to_string(d.sides) + ",\"flip\":" + (d.flip ? "true" : "false") +
         ",\"lines\":" + std::to_string(d.lines.size()) + ",\"vertices\":" + std::to_string(d.vertices) + ",\"polys\":" + std::to_string(d.polys) +
         ",\"grounded\":" + std::to_string(d.grounded) + ",\"offGround\":" + std::to_string(d.offGround) + ",\"age\":" + Num(std::min(now - d.t, 1e6)) +
         ",\"drawMs\":" + Num(d.drawMs) + ",\"drawMaxMs\":" + Num(d.drawMaxMs) + ",\"rays\":" + (d.on && d.level == 4 ? "true" : "false") + ",\"cm\":true}";  // cm: debugGeo takes u (numbers to the metre)
}

// our route as a custom GPS route on the minimap and map (gpsroute command, gps_route in the ini), from the bridge's
// points; HUD colour 21 is purple, as GTA's own route
struct GpsRoute {
  bool on = false;
  int colour = 21, max = 100, radar = 16, map = 16;  // max: GTA's own limit on points isn't documented
  bool take = true;  // the map's waypoint off the map meanwhile (TakeWaypoint)
  std::vector<P3> pts;
  int shown = 0;  // points given to the game
  // GTA's sat-nav by the minimap left on: the distance to the route's next point, which it shows for any custom route
  bool dist = false;
  int minimap = 0;  // the minimap movie's handle
  int gap = 0;      // frames the route stays off the map, for the game to start its sat-nav afresh
  int bigmap = -1;  // frames the big map stays on to lay the minimap out again after the movie was asked for (0: done)
} g_gps;

void ShowGpsRoute() {
  if (g_gps.shown) {
    CLEAR_GPS_CUSTOM_ROUTE();
    SET_GPS_CUSTOM_ROUTE_RENDER(FALSE, g_gps.radar, g_gps.map);
    g_gps.shown = 0;
  }
  if (!g_gps.on || g_gps.gap || g_gps.pts.size() < 2) return;
  START_GPS_CUSTOM_ROUTE(g_gps.colour, FALSE, TRUE);
  int n = std::min(static_cast<int>(g_gps.pts.size()), g_gps.max);
  for (int i = 0; i < n; i++) ADD_POINT_TO_GPS_CUSTOM_ROUTE(g_gps.pts[i].x, g_gps.pts[i].y, g_gps.pts[i].z);
  SET_GPS_CUSTOM_ROUTE_RENDER(TRUE, g_gps.radar, g_gps.map);
  g_gps.shown = n;
}

// The game has no switch for the sat-nav of a custom route, and a route that doesn't follow the player has it too. It
// gives the minimap movie the distance anew at each metre, which shows it, so the movie is told to hide it every frame.
// Asking for the movie leaves the minimap blank (an empty box, until the pause menu lays it out again); the big map
// shown for a frame lays it out the same way, so that follows each ask.
void HideGpsDistance() {
  if (g_gps.bigmap > 0 && --g_gps.bigmap == 0) SET_BIGMAP_ACTIVE(FALSE, FALSE);
  if (g_gps.gap && --g_gps.gap == 0) ShowGpsRoute();
  if (!g_gps.shown || g_gps.dist) return;
  if (!g_gps.minimap) {
    g_gps.minimap = REQUEST_SCALEFORM_MOVIE("minimap");
    g_gps.bigmap = -1;
    Log("minimap movie " + std::to_string(g_gps.minimap) + ", for the sat-nav");
  }
  if (!g_gps.minimap || !HAS_SCALEFORM_MOVIE_LOADED(g_gps.minimap)) return;
  if (g_gps.bigmap < 0) {
    SET_BIGMAP_ACTIVE(TRUE, FALSE);
    g_gps.bigmap = 2;
    Log("minimap laid out again after the movie was asked for");
  }
  if (BEGIN_SCALEFORM_MOVIE_METHOD(g_gps.minimap, "HIDE_SATNAV")) END_SCALEFORM_MOVIE_METHOD();
}

// "x,y,z;x,y,z;..." in metres
std::vector<P3> ParsePoints(const std::string &s) {
  std::vector<P3> out;
  const char *c = s.c_str(), *end = c + s.size();
  while (c < end) {
    float v[3];
    int n = 0;
    for (; n < 3 && c < end; n++) {
      char *next = nullptr;
      v[n] = strtof(c, &next);
      if (next == c) break;
      c = next;
      if (c < end && (*c == ',' || *c == ';')) c++;
    }
    if (n < 3) break;
    out.push_back({v[0], v[1], v[2]});
  }
  return out;
}

// While our route shows, the map's waypoint is taken off the map (in Enhanced nothing else hides GTA's own route line to
// it: SET_BLIP_ROUTE on its blip doesn't) and held here, reported in the state as the waypoint still, and given back
// with gpsroute off; a blip of our own marks it meanwhile. Within WAYPOINT_DONE m it's dropped, as GTA clears its own.
struct HeldWaypoint {
  bool held = false;
  float x = 0, y = 0, z = 0;
  int marker = 0;  // our blip
} g_waypoint;
constexpr float WAYPOINT_DONE = 20.0f;  // m

void RemoveWaypointMarker() {
  if (g_waypoint.marker && DOES_BLIP_EXIST(g_waypoint.marker)) REMOVE_BLIP(&g_waypoint.marker);
  g_waypoint.marker = 0;
}

void ReleaseWaypoint(bool restore) {
  if (!g_waypoint.held) return;
  g_waypoint.held = false;
  RemoveWaypointMarker();
  if (restore) SET_NEW_WAYPOINT(g_waypoint.x, g_waypoint.y);
  Log(std::string("waypoint ") + (restore ? "given back" : "reached") + " at " + Num(g_waypoint.x) + "," + Num(g_waypoint.y));
}

constexpr float WAYPOINT_AGAIN = 25.0f;  // m: a waypoint set this near the held one takes it off (TakeWaypoint)

void TakeWaypoint(double now) {
  static double next = 0;
  if (now < next) return;
  next = now + 0.25;
  bool keep = g_gps.on && g_gps.take;
  if (!keep) {
    ReleaseWaypoint(true);
    return;
  }
  if (g_waypoint.held && g_veh.handle && std::hypot(g_m.pos.x - g_waypoint.x, g_m.pos.y - g_waypoint.y) < WAYPOINT_DONE) {
    ReleaseWaypoint(false);
    return;
  }
  // a new one set on the map replaces it; taken only once our route shows, which needs the bridge's router
  if (g_gps.shown <= 0 || !IS_WAYPOINT_ACTIVE()) return;
  Vector3 w = GET_BLIP_INFO_ID_COORD(GET_FIRST_BLIP_INFO_ID(GET_WAYPOINT_BLIP_ENUM_ID()));
  SET_WAYPOINT_OFF();
  if (g_waypoint.held && std::hypot(w.x - g_waypoint.x, w.y - g_waypoint.y) < WAYPOINT_AGAIN) {
    // set again on the one held (its blip is no waypoint of the map's, so the map has none to take off): as on the
    // game's map, a waypoint set where one is takes it off
    g_waypoint.held = false;
    RemoveWaypointMarker();
    Log("waypoint taken off at " + Num(g_waypoint.x) + "," + Num(g_waypoint.y) + ": set again on the held one");
    return;
  }
  RemoveWaypointMarker();
  g_waypoint = {true, w.x, w.y, w.z, ADD_BLIP_FOR_COORD(w.x, w.y, w.z)};
  if (g_waypoint.marker) {
    SET_BLIP_SPRITE(g_waypoint.marker, 8);  // the waypoint's own sprite
    SET_BLIP_COLOUR(g_waypoint.marker, 27);  // purple
  }
  Log("waypoint taken at " + Num(w.x) + "," + Num(w.y) + " while our route shows");
}

// the map's waypoint, or the one held while our route shows
bool WaypointAt(Vector3 &w) {
  if (g_waypoint.held) {
    w = Vector3{};
    w.x = g_waypoint.x, w.y = g_waypoint.y, w.z = g_waypoint.z;
    return true;
  }
  if (!IS_WAYPOINT_ACTIVE()) return false;
  w = GET_BLIP_INFO_ID_COORD(GET_FIRST_BLIP_INFO_ID(GET_WAYPOINT_BLIP_ENUM_ID()));
  return true;
}

// Where a mission's GPS route goes: missions route to a blip of their own (SET_BLIP_ROUTE), not the map's waypoint, or
// along a multi-point route. Reported apart from the waypoint, and only read: the waypoint commands and the take while
// our route shows never touch it. The blips are searched by sprite, a slice each tick; the nearest routed one wins.
struct MissionRoute {
  int blip = 0;
  bool multi = false;  // no routed blip: the end of the multi-point route
  Vector3 at{};
  int sprite = 0, best = 0;  // the search: its next sprite, and the nearest routed blip so far this pass
  float bestDist = 0;
  double nextMulti = 0;
} g_mission;
constexpr int BLIP_SPRITES = 1024, SPRITES_PER_TICK = 64;

void LogMission(const char *what) {
  Log(std::string("mission route ") + what + " at " + Num(g_mission.at.x) + "," + Num(g_mission.at.y));
}

void UpdateMission(double now) {
  MissionRoute &m = g_mission;
  int waypointSprite = GET_WAYPOINT_BLIP_ENUM_ID();  // the waypoint's route is its own, and so is our marker of it
  for (int end = m.sprite + SPRITES_PER_TICK; m.sprite < end && m.sprite < BLIP_SPRITES; m.sprite++) {
    if (m.sprite == waypointSprite) continue;
    for (int b = GET_FIRST_BLIP_INFO_ID(m.sprite); DOES_BLIP_EXIST(b); b = GET_NEXT_BLIP_INFO_ID(m.sprite)) {
      if (!DOES_BLIP_HAVE_GPS_ROUTE(b)) continue;
      Vector3 p = GET_BLIP_INFO_ID_COORD(b), me = GET_ENTITY_COORDS(PLAYER_PED_ID(), TRUE);
      float d = std::hypot(p.x - me.x, p.y - me.y);
      if (!m.best || d < m.bestDist) m.best = b, m.bestDist = d;
    }
  }
  if (m.sprite >= BLIP_SPRITES) {
    if (m.best != m.blip) {
      if (m.best) m.at = GET_BLIP_INFO_ID_COORD(m.best), m.multi = false;
      LogMission(m.best ? "to a blip" : "to a blip gone");
      m.blip = m.best;
    }
    m.sprite = 0, m.best = 0;
  }
  if (m.blip && (!DOES_BLIP_EXIST(m.blip) || !DOES_BLIP_HAVE_GPS_ROUTE(m.blip))) {
    m.blip = 0;
    LogMission("to a blip gone");
  }
  if (m.blip) {
    m.at = GET_BLIP_INFO_ID_COORD(m.blip);  // a blip on a car or a ped moves
    return;
  }
  if (now < m.nextMulti) return;
  m.nextMulti = now + 0.5;
  // asked for far past its end, a GPS route gives its end; not our own custom route's end, if the slots ever share
  Vector3 p{};
  bool multi = GET_POS_ALONG_GPS_TYPE_ROUTE(&p, TRUE, 100000.0f, 2) && (p.x != 0 || p.y != 0);
  if (multi && g_gps.shown && std::hypot(p.x - g_gps.pts[g_gps.shown - 1].x, p.y - g_gps.pts[g_gps.shown - 1].y) < 5.0f) multi = false;
  if (multi) m.at = p;
  if (multi != m.multi) m.multi = multi, LogMission(multi ? "multi-point" : "multi-point gone");
}

// "mission":{"dest":[x,y],"from":"blip"|"multi"}, or nothing
std::string MissionState() {
  const MissionRoute &m = g_mission;
  if (!m.blip && !m.multi) return "";
  return "\"mission\":{\"dest\":[" + Num(m.at.x) + "," + Num(m.at.y) + "],\"from\":\"" + (m.blip ? "blip" : "multi") + "\"}";
}

std::string GpsState() {
  return "\"gpsRoute\":{\"on\":" + std::string(g_gps.on ? "true" : "false") + ",\"points\":" + std::to_string(g_gps.shown) + ",\"max\":" +
         std::to_string(g_gps.max) + ",\"dist\":" + (g_gps.dist ? "true" : "false") +
         ",\"waypointHeld\":" + (g_waypoint.held ? "true" : "false") + "}";
}

// GTA's own GPS directions to a point, while asked for (gtadirs command), to compare with our router's
struct GtaDirections {
  bool on = false;
  float x = 0, y = 0, z = 0;
  int direction = -1, result = 0;
  float p5 = 0, dist = 0;  // dist: decimetres to the next junction, as the game gives it
  double next = 0;
} g_dirs;

std::string DirectionsState(double now) {
  GtaDirections &d = g_dirs;
  if (!d.on) return "";
  if (now >= d.next) {
    d.next = now + 0.25;
    uint64_t dir = 0, p5 = 0, dist = 0;
    d.result = GENERATE_DIRECTIONS_TO_COORD(d.x, d.y, d.z, FALSE, &dir, &p5, &dist);
    d.direction = static_cast<int32_t>(static_cast<uint32_t>(dir));
    std::memcpy(&d.p5, &p5, sizeof(float));
    std::memcpy(&d.dist, &dist, sizeof(float));
  }
  return "\"gtaDirs\":{\"to\":[" + Num(d.x) + "," + Num(d.y) + "," + Num(d.z) + "],\"direction\":" + std::to_string(d.direction) + ",\"dist\":" +
         Num(d.dist / 10.0f) + ",\"rawDist\":" + Num(d.dist) + ",\"p5\":" + Num(d.p5) + ",\"result\":" + std::to_string(d.result) + "}";
}

// the street the car is on, which the bridge guesses a speed limit from
std::string Street(double now) {
  static std::string street;
  static double next = 0;
  if (now < next) return street;
  next = now + 0.5;
  uint64_t hash = 0, crossing = 0;
  GET_STREET_NAME_AT_COORD(g_m.pos.x, g_m.pos.y, g_m.pos.z, &hash, &crossing);
  const char *name = hash ? GET_STREET_NAME_FROM_HASH_KEY(static_cast<Hash>(hash)) : nullptr;
  street.clear();
  for (const char *c = name; c && *c; c++)
    if (*c != '"' && *c != '\\' && static_cast<unsigned char>(*c) >= 0x20) street += *c;
  return street;
}

// the map's waypoint, whenever there is one, and GTA's GPS route to it where it has one (none while held, on foot, or
// still being found): a point every 5 m from the car for up to 500 m, fewer where it ends; and a mission's route's end
std::string Route(double now) {
  static std::string route;
  static double next = 0;
  if (now < next) return route;
  next = now + 0.2;
  route.clear();
  Vector3 w{};
  if (WaypointAt(w)) {
    std::string pts;
    Vector3 last{};
    for (float d = 0; !g_waypoint.held && d <= 500.0f; d += 5.0f) {
      Vector3 p{};
      if (!GET_POS_ALONG_GPS_TYPE_ROUTE(&p, TRUE, d, 0)) break;
      if (d > 0 && p.x == last.x && p.y == last.y) break;  // past the end, it gives the end again
      pts += std::string(pts.empty() ? "[" : ",") + "[" + Num(std::round(p.x * 10) / 10) + "," + Num(std::round(p.y * 10) / 10) + "]";
      last = p;
    }
    route = "\"waypoint\":[" + Num(w.x) + "," + Num(w.y) + "]";
    if (!pts.empty()) route += ",\"route\":" + pts + "]";
  }
  std::string mission = MissionState();
  if (!mission.empty()) route += (route.empty() ? "" : ",") + mission;
  return route;
}

constexpr float LANE_WIDTH = 5.4f;

// GTA's road at a point, for a car heading that way: its lanes that way and back, and the offsets right of the road's
// line of the point and of the lanes' left edge; false off the roads or across one
struct RoadLanes {
  float dirX = 0, dirY = 0;  // the road's direction the car's way, a unit vector
  int n = 0, back = 0;
  float median = 0, right = 0, leftEdge = 0;
};
bool RoadLanesAtPoint(const Vector3 &p, float heading, RoadLanes &r) {
  Vector3 a{}, b{};
  int toA = 0, toB = 0;
  if (!GET_CLOSEST_ROAD(p.x, p.y, p.z, 1.0f, 1, &a, &b, &toA, &toB, &r.median, FALSE)) return false;
  float dx = b.x - a.x, dy = b.y - a.y, len = std::hypot(dx, dy);
  if (len < 1.0f) return false;
  float off = std::remainder(heading - (std::atan2(dy, dx) / DEG - 90), 360.0f);
  bool towardsB = std::fabs(off) < 30;
  if (!towardsB && std::fabs(off) < 150) return false;  // turning, or on a crossing road
  float sign = towardsB ? 1.0f : -1.0f;
  r.dirX = dx / len * sign;
  r.dirY = dy / len * sign;
  r.right = ((p.x - a.x) * dy - (p.y - a.y) * dx) / len * sign;
  r.n = towardsB ? toB : toA;
  r.back = towardsB ? toA : toB;
  // lanes run out from the median's edge on a two-way road, and are centred on the road's line on a one-way one
  r.leftEdge = r.back > 0 ? r.median / 2 : -r.n * LANE_WIDTH / 2;
  return r.n > 0;
}
bool RoadLanesAt(Vector3 p, float heading, RoadLanes &r) {
  // GTA links some nodes to roads across, so look a little ahead or behind for the road this way too
  for (float d : {0.0f, 5.0f, 10.0f, -5.0f}) {
    Vector3 q = p;
    q.x -= std::sin(heading * DEG) * d;
    q.y += std::cos(heading * DEG) * d;
    if (RoadLanesAtPoint(q, heading, r)) return true;
  }
  return false;
}

// the car's lane, counted from the left, of the lanes its way, as "lane":[i,n]; negative in the oncoming lanes, and empty
// off GTA's roads or across them. Lanes are 5.4 m wide, outward from the median's edge on a two-way road and centred on
// its path nodes on a one-way one.
std::string Lane(double now) {
  static std::string lane;
  static double next = 0;
  if (now < next) return lane;
  next = now + 0.2;
  lane.clear();
  RoadLanes r;
  if (!RoadLanesAt(g_m.pos, g_m.heading, r)) return lane;
  float across = r.right - r.leftEdge;
  // the median counts as the inside lane, until the car is a quarter of a lane past it
  int i = across < -r.median - LANE_WIDTH / 4 ? std::max(static_cast<int>(std::floor((across + r.median) / LANE_WIDTH)), -r.back)
                                              : std::clamp(static_cast<int>(std::floor(across / LANE_WIDTH)), 0, r.n - 1);
  lane = "\"lane\":[" + std::to_string(i) + "," + std::to_string(r.n) + "]";
  return lane;
}

// what the traffic around shows of the light ahead, as "traffic":{red, crossing, peds}: AI cars going our way that wait at
// a red light (or queue behind one; they all clear when it turns green, before moving), cars crossing ahead, and
// pedestrians just in front
std::string Traffic(double now) {
  static std::string traffic;
  static double next = 0;
  if (now < next || !g_veh.handle) return traffic;
  next = now + 0.2;
  int red = 0, crossing = 0, peds = 0;
  int slots[2 + 2 * 32] = {32};
  int count = GET_PED_NEARBY_VEHICLES(PLAYER_PED_ID(), slots);
  for (int i = 0; i < std::min(count, 32); i++) {
    Vehicle v = slots[2 + 2 * i];
    if (v == g_veh.handle || !DOES_ENTITY_EXIST(v)) continue;
    Vector3 q = GET_ENTITY_COORDS(v, TRUE);
    Vector3 rel = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(g_veh.handle, q.x, q.y, q.z);
    float dh = std::fabs(std::remainder(GET_ENTITY_HEADING(v) - g_m.heading, 360.0f));
    if (dh < 30 && std::fabs(rel.x) < 15 && rel.y > -40 && rel.y < 25 && IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS(v)) red++;
    else if (dh > 60 && dh < 120 && std::fabs(rel.x) < 30 && rel.y > 3 && rel.y < 40 && GET_ENTITY_SPEED(v) > 3) crossing++;
  }
  count = GET_PED_NEARBY_PEDS(PLAYER_PED_ID(), slots, -1);
  for (int i = 0; i < std::min(count, 32); i++) {
    Ped ped = slots[2 + 2 * i];
    if (!DOES_ENTITY_EXIST(ped) || IS_PED_DEAD_OR_DYING(ped, TRUE)) continue;
    Vector3 q = GET_ENTITY_COORDS(ped, TRUE);
    Vector3 rel = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(g_veh.handle, q.x, q.y, q.z);
    if (std::fabs(rel.x) < 2.5f && rel.y > 1 && rel.y < 12) peds++;
  }
  traffic = "\"traffic\":{\"red\":" + std::to_string(red) + ",\"crossing\":" + std::to_string(crossing) + ",\"peds\":" + std::to_string(peds) + "}";
  return traffic;
}

// m around the car (right, behind, ahead, up or down) that "nearby" reports vehicles within, for the bridge's blind-spot
// monitor (gta5_blindspot.py) and the map driver (gta5_mapdrive.py: vehicles in its way, which it must see a stop's
// length ahead from freeway speed, and crossing or oncoming traffic, a few seconds' travel to either side ahead of the car);
// up or down in the car's frame, so a whole grade's length ahead counts
constexpr float NEARBY_SIDE = 15.0f, NEARBY_BEHIND = 45.0f, NEARBY_AHEAD = 120.0f, NEARBY_SIDE_AHEAD = 40.0f, NEARBY_LEVEL = 4.0f;
// and pedestrians on foot, for the map driver: those in its way or walking into it, a stop's length ahead at city speeds
constexpr float NEARBY_PED_SIDE = 25.0f, NEARBY_PED_BEHIND = 5.0f, NEARBY_PED_AHEAD = 60.0f;

// every vehicle in the game's pool, into handles
using VehicleHandles = std::array<int, 1024>;
int AllVehicles(VehicleHandles &handles) {
  // ScriptHookV's pool walk sees every vehicle; the player's nearby vehicles are only those its ped has noticed
  using GetAll = int (*)(int *, int);
  static GetAll getAll = [] {
    HMODULE shv = GetModuleHandleW(L"ScriptHookV.dll");
    return shv ? reinterpret_cast<GetAll>(GetProcAddress(shv, "?worldGetAllVehicles@@YAHPEAHH@Z")) : nullptr;
  }();
  int size = static_cast<int>(handles.size());
  if (getAll) return std::clamp(getAll(handles.data(), size), 0, size);
  int slots[2 + 2 * 32] = {32};
  int count = std::clamp(GET_PED_NEARBY_VEHICLES(PLAYER_PED_ID(), slots), 0, 32);
  for (int i = 0; i < count; i++) handles[i] = slots[2 + 2 * i];
  return count;
}

// every ped in the game's pool, likewise
int AllPeds(VehicleHandles &handles) {
  using GetAll = int (*)(int *, int);
  static GetAll getAll = [] {
    HMODULE shv = GetModuleHandleW(L"ScriptHookV.dll");
    return shv ? reinterpret_cast<GetAll>(GetProcAddress(shv, "?worldGetAllPeds@@YAHPEAHH@Z")) : nullptr;
  }();
  int size = static_cast<int>(handles.size());
  if (getAll) return std::clamp(getAll(handles.data(), size), 0, size);
  int slots[2 + 2 * 32] = {32};
  int count = std::clamp(GET_PED_NEARBY_PEDS(PLAYER_PED_ID(), slots, -1), 0, 32);
  for (int i = 0; i < count; i++) handles[i] = slots[2 + 2 * i];
  return count;
}

// Static things in the way of the car's next OBST_AHEAD m (a stop's length from 12 m/s, with the time it takes to
// begin one), for the map driver (gta5_mapdrive.py, and drive.py's avoid), whose plan can lead
// into what its map doesn't show: capsules swept along the way the car will go (SweepPath: the line ahead the driver
// sends beside its plan, the blue line's, which moves over where it steers round a thing and goes on where the plan
// stops; the arc the car is turning on when there is none fresh or the nose is off it), from OBST_BACK behind its
// driven point (the inner side of its body in a turn) and on straight past the line's end; three side
// by side across its body and OBST_WIDEN beyond (a post or a pole anywhere in its width is met: thin lines a metre
// apart passed either side of one), in two layers: from OBST_LOW m above its bottom (a kerb taller than about 0.2 m)
// and up to OBST_TOP under its roof (a trailer's bed, a barrier's arm), against the map's collision and objects
// (props, posts), not vehicles or peds. See-through surfaces count (chain-link, mesh fences: OBST_OPTIONS keeps only
// glass and what has no collision out). The game starts no more than ten such tests at once (the eleventh and on come
// back with no handle, silently), so a round sends six: one piece of the way, the near part (to OBST_SEG past the
// nose) and the far part (on to OBST_AHEAD) turn about. A part is cut in straight pieces that leave the path by no
// more than OBST_SAG (one piece on a straight, several round a tight bend: each piece of a part is swept in turn).
// The capsules follow the surface under the way (SweepPath, SurfaceAt), each layer as high over the ground the wheels
// will be on there as over the car's own, square to that ground (the car's floor and roof as it will stand there,
// tipped as the piece is: laid straight up, a 38-degree slope left the low ones half their room over it), and a piece
// is also cut where the path's height leaves its chord by more than OBST_SAG (a crest, a dip). A capsule begins its
// radius on from its piece's start: its round end does not reach back into the piece before, whose ground is not its
// own. A hit counts only on a surface facing
// the car (its normal within asin(OBST_FACE) of level): a ramp, a bank or a speed bump faces up.
// Asynchronous probes, a batch at most every OBST_EVERY s, read once all are done: "x,y" m right and forward of the
// car's origin for each hit, comma separated pairs in brackets (each piece's latest round). The hits on ground that faces up are kept beside them
// (g_obstRise: "x,y,h,g", h m above the ground under the car, g that of the swept path's ground there; null where
// none): a trailer's loading ramp or a bank.
// Every hit is also kept whole (g_obstRays: "x,y,h,kind,model,nx,ny,nz,ray,s,round,way,g,grade"), undersides too: kind is the entity's
// type as the game gives it (0 the map, 1 a ped, 2 a vehicle, 3 an object), model its model's hash (0 for the map),
// nx, ny the surface's normal m right and forward of the car and nz up (the world's up, not the car's), ray the line
// that met it (side 0..2 left to right times 3, plus layer 0..1 low to top, plus 10 on the far part, plus
// 100 for a hit behind what the same line met on a nearer piece: those are in neither of the other lists), s m along
// the swept way from the driven point (the hit's own place along it: a capsule's round end reaches its radius past
// its piece), round the round that met it, way the capsule's own heading (deg left of the
// car's: round a bend, "across the way" is across the capsule's), g as in g_obstRise, grade the rise per metre of the
// capsule that met it (null on the car's plane): the driver holds a hit in that frame. g_obstSwept: each capsule of each piece's latest
// round as "x0,y0,x1,y1,r,ray,round" (m right and forward of the car), from where it began to where it met something
// or ended: what was looked at and found clear, for the driver to let go of a hit that is not there.
constexpr float OBST_AHEAD = 36.0f, OBST_SEG = 12.0f, OBST_LOW = 0.3f, OBST_TOP = 0.15f, OBST_WIDEN = 0.2f, OBST_FACE = 0.6f;
constexpr float OBST_BACK = 1.0f, OBST_SAG = 0.25f, OBST_OFF_PLAN = 1.0f;  // m: behind the driven point the near part begins; a piece's chord off the path at most; the nose this far off the plan line: the arc swept
// m: a plan backwards ("v", the map driver backing or turning round) whose start is within OBST_OFF_PLAN of the tail, with
// none ahead, is swept from OBST_BACK ahead of the driven point back along it and on to this far past the tail: the
// driver holds a backing's and a turning round's swept body clear of what is met there (drive.py things_near)
constexpr float OBST_REV_AHEAD = 12.0f;
constexpr double OBST_EVERY = 0.07;  // a round is one piece of one part: the parts turn about
constexpr int OBST_FLAGS = 1 | 16, OBST_OPTIONS = 1 | 4;  // map and objects; glass and no-collision left out, see-through kept
constexpr int OBST_PIECES = 8;  // pieces of a part at most (the last stretched to the part's end)
// m: a point's probed ground is kept while it stays within PATH_Z_STEP, plus PATH_Z_DRIFT for each metre between, of
// the height the path's grade or the driver's own rise or fall carries on from the last point kept (or the wheels
// roll up to it: Rolls in SweepPath); m per m: the steepest grade carried on, that of the steepest face SurfaceAt
// takes as turned up (tan(acos(OBST_FACE)): a rock step on a dirt trail reaches 1.25); m between the ground probes
// past the plan's end
constexpr float PATH_Z_STEP = 0.15f, PATH_Z_DRIFT = 0.06f, PATH_Z_GRADE = 1.33f, PATH_EXTEND_STEP = 2.0f;
// What the wheels roll up, held as the driver holds a hit (drive.py RAY_FACE, RAY_WALL): a rise is sheer where it is
// steeper than acos(OBST_FACE) from the path's own grade there (the car's pose once there), or steeper than
// acos(OBST_WALL) in the world, a wall on any slope; m: what stands sheer between two points of the path may come
// to no more than this (a kerb's height; the low capsules pass OBST_LOW over the ground). A rock step's 66-degree
// face up a 58 % trail is 36 degrees off the path, a crate's upright face is sheer anywhere
constexpr float OBST_WALL = 0.25f, PATH_Z_SHEER = 0.25f;
// the surface probes under the path (SurfaceAt): m above and below the height guessed, at most this many new ones a
// round (the rest wait for later rounds, the plan's own ground standing in), on a grid of this many m
constexpr float SURFACE_ABOVE = 2.5f, SURFACE_BELOW = 4.0f, SURFACE_GRID = 0.25f;
// m: a point of the driver's line is probed from SURFACE_ABOVE over the height it was sent at or, where the path's
// ground carried on to it lies higher (by SENT_RAISE at most), from CARRIED_ABOVE over that: the map's heights, made
// with the game's ground, lay 1.3 to 4.5 m under a trail's rock slab at a lane join (flag 856), and a probe begun
// inside the slab met the ground under it. Begun just over the ground the wheels will be on, not SURFACE_ABOVE over
// it, the probe starts under any deck or roof the car can pass beneath
constexpr float SENT_RAISE = 4.5f, CARRIED_ABOVE = 1.0f;
// between the path's points the surface is probed every SURFACE_GRID, and every SURFACE_FINEST where it rises too
// steeply to tell a rock's face from an upright one; at most this many new ones a round
constexpr float SURFACE_FINEST = 0.0625f;
constexpr int SURFACE_PROBES = 8, SURFACE_ROLL = 32;
// the body's reach out of the line on a bend (it turns about its rear axle, this far behind its origin: drive.py's
// LR_M): the capsules reach as far past it on the bend's outer side as OBST_WIDEN past its side; 1/m: the most bend
constexpr float OBST_LR = 1.0f, OBST_BEND_K = 0.25f;

std::string g_obstRise, g_obstRays, g_obstSwept;
// the latest round's path ground for the driver, which slows where its grade breaks sharply (a crest, a step: drive.py
// break_caps): "s0,step,h,h,..." from s0 m along the way every step m, h m over the car's bottom (null: none)
std::string g_obstGround;
constexpr float PATH_GROUND_STEP = 0.5f;
int g_obstPlan = 0;  // the last round swept the driver's plan (1), the way ahead it sends beside it (2), its plan backwards (3), or the car's arc (0)
float g_obstBottom = 0;  // the car's model's bottom, under its origin

// the rays view's colours (DrawRays and its legend)
struct Rgb {
  int r, g, b;
};
constexpr Rgb RAYS_CLEAR{40, 230, 60}, RAYS_MET{255, 40, 60}, RAYS_GROUND{0, 200, 255};
constexpr Rgb HIT_MAP{245, 245, 245}, HIT_PED{245, 245, 255}, HIT_OBJECT{255, 60, 255}, HIT_VEHICLE{60, 120, 255};
constexpr Rgb SAID_THING{255, 40, 40}, SAID_LIP{255, 230, 0}, SAID_SIDE{150, 150, 150}, SAID_ROUND{255, 140, 0};  // the driver's raydbg kinds T, L, S, A

// what the rays view draws (DrawRays): each capsule of each piece's latest round, and its hit
struct ObstCap {
  Vector3 a, b;  // from where it began to where it met something or ended
  float r;
  bool hit;
  int ray, round;
};
struct ObstHit {
  Vector3 p, n;
  int kind;
  unsigned model;
  int ray, round;
  float s, way;
  float ground;  // the swept path's ground at s (world z); NaN: none
  float grade;  // the rise per metre of the capsule that met it; NaN: on the car's plane
};

using ObjectHandles = std::array<int, 8192>;
int AllObjects(ObjectHandles &handles);

// a model read that cannot take the script down with it
static int ModelOrFault(Entity e, unsigned *model) {
  __try {
    *model = static_cast<unsigned>(GET_ENTITY_MODEL(e));
    return 1;
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    return 0;
  }
}

// Whether entity e rides on the car: attached to it, or to something attached to it (a mission's crate on the bed, a
// towed trailer). Only for a handle found in the game's pools (HitKind's warning below).
static bool OnCar(Entity e, Entity car) {
  for (int up = 0; e && car && up < 4; up++) {
    e = GET_ENTITY_ATTACHED_TO(e);
    if (e == car) return true;
  }
  return false;
}

// What a ray's hit entity is: 3 an object, 2 a vehicle, 1 a ped, 0 the map, and its model for the first three. Told by
// finding the handle in the game's pools, never by asking the game about the handle itself: the handle a probe gives
// for a hit on the map is no script entity, and GET_ENTITY_TYPE on one faulted in the game and ended the script.
static int HitKind(Entity e, double now, unsigned *model) {
  static std::unordered_map<int, int> known;
  static double next = 0;
  *model = 0;
  if (!e) return 0;
  if (now >= next) {
    next = now + 0.5;
    known.clear();
    static ObjectHandles objects;
    static VehicleHandles others;
    int n = AllObjects(objects);
    for (int i = 0; i < n; i++) known[objects[i]] = 3;
    n = AllVehicles(others);
    for (int i = 0; i < n; i++) known[others[i]] = 2;
    n = AllPeds(others);
    for (int i = 0; i < n; i++) known[others[i]] = 1;
  }
  auto it = known.find(e);
  if (it == known.end()) return 0;
  static bool told = false;
  if (!ModelOrFault(e, model) && !told) {
    told = true;
    Log("obstacle rays: a hit entity's model could not be read");
  }
  return it->second;
}

// the way the sweep follows, in world x, y with metres along it from the driven point (negative behind), and the
// ground under it (world z): known, the surface probed there (the map's, not an object's top), else a stand-in for it
struct ObstPath {
  std::vector<float> x, y, s, z;
  std::vector<char> known;
};

static size_t PathSeg(const ObstPath &p, float s, float &t) {
  size_t i = std::clamp<size_t>(std::upper_bound(p.s.begin(), p.s.end(), s) - p.s.begin(), 1, p.s.size() - 1);
  t = std::clamp((s - p.s[i - 1]) / std::max(p.s[i] - p.s[i - 1], 1e-6f), 0.0f, 1.0f);
  return i;
}

static void PathAt(const ObstPath &p, float s, float &x, float &y) {
  float t;
  size_t i = PathSeg(p, s, t);
  x = p.x[i - 1] + (p.x[i] - p.x[i - 1]) * t, y = p.y[i - 1] + (p.y[i] - p.y[i - 1]) * t;
}

static float PathZ(const ObstPath &p, float s) {
  if (p.z.size() < 2) return NAN;
  float t;
  size_t i = PathSeg(p, s, t);
  return p.z[i - 1] + (p.z[i] - p.z[i - 1]) * t;
}

// The surface the capsules meet under a point, straight down against the same collision (map and objects), kept by
// where it is: on a rocky dirt climb the game's ground (GET_GROUND_Z_FOR_3D_COORD, and the map's heights made with
// it) is the terrain up to 0.7 m under the rocks the car drives on. Probed on a grid, and carried from there to the
// point along its own face (as probed it lay up to half a step off: 0.2 m of height on a ledge's face). -> 1: found
// (z, and nz how far it faces up), 0: none found, -1: none probed yet (budget: the probes this round may still start)
struct SurfaceHit {
  float z, nx, ny, nz;  // NaN z: none
  double t;
  bool object;  // an object's top (a prop), not the map's
};
static std::unordered_map<uint64_t, SurfaceHit> g_surface;
static int SurfaceProbe(float x, float y, float guess, double now, int &budget, float grid, float &z, float &nz, bool *object = nullptr) {
  float qx = std::round(x / grid) * grid, qy = std::round(y / grid) * grid;
  auto cell = [](float v) { return uint64_t(std::llround(v) & 0x1FFFFF); };
  uint64_t key = (cell(qx / SURFACE_FINEST) << 42) | (cell(qy / SURFACE_FINEST) << 21) | cell(guess * 0.5f);
  auto it = g_surface.find(key);
  if (it == g_surface.end() || (!std::isfinite(it->second.z) && now - it->second.t > GROUND_RETRY)) {
    if (budget <= 0) return -1;
    budget--;
    int test = START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE(qx, qy, guess + SURFACE_ABOVE, qx, qy, guess - SURFACE_BELOW, OBST_FLAGS, g_veh.handle, 7);
    BOOL hit = FALSE;
    Vector3 end{}, normal{};
    Entity e = 0;
    bool found = GET_SHAPE_TEST_RESULT(test, &hit, &end, &normal, &e) == 2 && hit;
    unsigned model;
    bool prop = found && HitKind(e, now, &model) == 3;
    if (g_surface.size() > GROUND_KEEP) g_surface.clear();
    it = g_surface.insert_or_assign(key, SurfaceHit{found ? end.z : NAN, normal.x, normal.y, normal.z, now, prop}).first;
  }
  const SurfaceHit &h = it->second;
  if (!std::isfinite(h.z)) return 0;
  nz = h.nz;
  if (object) *object = h.object;
  z = h.nz > OBST_WALL ? h.z - (h.nx * (x - qx) + h.ny * (y - qy)) / h.nz : h.z;
  return 1;
}
// only a face turned up counts as what a point of the path stands on
static bool SurfaceAt(float x, float y, float guess, double now, int &budget, float &z, bool *object = nullptr) {
  float found, nz;
  if (SurfaceProbe(x, y, guess, now, budget, SURFACE_GRID, found, nz, object) <= 0 || nz <= OBST_FACE) return false;
  z = found;
  return true;
}

// The height of what stands sheer in the world (steeper than acos(OBST_WALL)) between two probes of the surface a
// step apart, looked at every SURFACE_FINEST where the rise between them is steeper than the wheels take: a rock's
// 66-degree face is found by the probes between, an upright one never is. -1: a probe still to come
static float SheerBetween(float xl, float yl, float zl, float xr, float yr, float zr, double now, int &budget) {
  constexpr float WALL_GRADE = 3.87f;  // tan(acos(OBST_WALL))
  float run = std::hypot(xr - xl, yr - yl), rise = zr - zl;
  if (rise <= 0 || rise <= run * PATH_Z_GRADE) return 0;
  if (run <= SURFACE_FINEST * 1.5f) return rise > run * WALL_GRADE ? rise : 0;
  float xm = (xl + xr) / 2, ym = (yl + yr) / 2, zm, nz;
  int got = SurfaceProbe(xm, ym, (zl + zr) / 2, now, budget, SURFACE_FINEST, zm, nz);
  if (got < 0) return -1;
  if (!got || nz <= OBST_WALL) return rise;
  float a = SheerBetween(xl, yl, zl, xm, ym, zm, now, budget), b = SheerBetween(xm, ym, zm, xr, yr, zr, now, budget);
  return a < 0 || b < 0 ? -1 : a + b;
}

// the way ahead the driver sends beside its plan (the plan's line, on past where the plan stops: at a stop the plan is
// empty), else its plan line, while fresh and the nose is within OBST_OFF_PLAN of it (the car's own way, moved over
// round what it steers past), else its plan backwards while fresh and the tail within OBST_OFF_PLAN of it (swept the
// other way: from OBST_BACK ahead of the driven point, past the tail), else the arc the car is turning on; from
// OBST_BACK behind the driven point, and on straight past the end. The ground under it from the car's own (bottom: its model's, under its origin) on: the surface
// under each point (SurfaceAt; until probed, the line's own ground, or the game's along the arc) while it keeps to the
// grade the path ran at, or to the driver's own rise or fall, from the last point kept, or the wheels roll up to it
// from there (nothing sheer over PATH_Z_SHEER stands in the surface between), else the driver's own rise or fall
// carried on (else the grade), so a probe that found a crate's or a wall's top is not taken for the road
static ObstPath SweepPath(const Vector3 &o, float bottom, float front, float rear, double now, int &onPlan) {
  ObstPath p;
  float h = g_m.heading * DEG, fx = -std::sin(h), fy = std::cos(h);
  // whether an end of the car (m ahead of its origin: the nose, or less than 0 the tail) is within OBST_OFF_PLAN of a line
  auto onLine = [&](const std::vector<P3> &line, float end) {
    float nx = o.x + fx * end, ny = o.y + fy * end, best = 1e9f;
    for (size_t i = 1; i < line.size(); i++) {
      const P3 &a = line[i - 1], &b = line[i];
      float dx = b.x - a.x, dy = b.y - a.y, l2 = std::max(dx * dx + dy * dy, 1e-6f);
      float u = std::clamp(((nx - a.x) * dx + (ny - a.y) * dy) / l2, 0.0f, 1.0f);
      best = std::min(best, std::hypot(a.x + u * dx - nx, a.y + u * dy - ny));
    }
    return line.size() >= 2 && best <= OBST_OFF_PLAN;
  };
  onPlan = 0;
  const std::vector<P3> *line = nullptr;
  const std::vector<float> *sent = nullptr;
  if (now - g_plan.t < PLAN_STALE) {
    if (onLine(g_plan.way, front)) {
      line = &g_plan.way, onPlan = 2;
      sent = g_plan.wayZ.size() == line->size() ? &g_plan.wayZ : nullptr;
    } else {
      for (size_t k = 0; k < g_plan.lines.size(); k++)
        if (g_plan.lines[k].first == 'V' && onLine(g_plan.lines[k].second, front)) {
          line = &g_plan.lines[k].second, onPlan = 1;
          sent = k < g_plan.mapZ.size() && g_plan.mapZ[k].size() == line->size() ? &g_plan.mapZ[k] : nullptr;
        }
      // with none ahead, the plan backwards from the tail (a backing, a turning round's move): swept that way
      for (size_t k = 0; !line && k < g_plan.lines.size(); k++)
        if (g_plan.lines[k].first == 'v' && onLine(g_plan.lines[k].second, -rear)) {
          line = &g_plan.lines[k].second, onPlan = 3;
          sent = k < g_plan.mapZ.size() && g_plan.mapZ[k].size() == line->size() ? &g_plan.mapZ[k] : nullptr;
        }
    }
  }
  // the way the car will go (backwards: behind it), its end that leads, and how far past that the way is swept
  float dir = onPlan == 3 ? -1.0f : 1.0f, wx = fx * dir, wy = fy * dir, lead = onPlan == 3 ? rear : front, reach = onPlan == 3 ? OBST_REV_AHEAD : OBST_AHEAD;
  auto add = [&](float x, float y, float z, bool known) {
    if (!p.x.empty()) {
      float d = std::hypot(x - p.x.back(), y - p.y.back());
      if (d < 0.05f) return;
      p.s.push_back(p.s.back() + d);
    } else {
      p.s.push_back(-OBST_BACK);
    }
    p.x.push_back(x), p.y.push_back(y), p.z.push_back(z), p.known.push_back(known);
  };
  float slope = std::tan(std::clamp(g_m.grade, -1.2f, 1.2f)) * dir, zc = o.z + bottom;
  int budget = SURFACE_PROBES;
  // behind the car the surface it stood on, not what its pitch makes of it: on a ledge its tail is over the ground above
  float behind = zc - OBST_BACK * slope, under, facing;
  bool stood = SurfaceProbe(o.x - wx * OBST_BACK, o.y - wy * OBST_BACK, behind, now, budget, SURFACE_GRID, under, facing) > 0 && facing > OBST_WALL && std::fabs(under - behind) < 1.0f;
  if (stood) behind = under;
  add(o.x - wx * OBST_BACK, o.y - wy * OBST_BACK, behind, stood);
  add(o.x, o.y, zc, true);
  // First each point's ground as probed (NaN: none) and the height the driver sent for it, then what is kept of them.
  // The last point gathered: where, how far along, its height (or the guess carried on), the grade to it, the one before
  struct Cand {
    float x, y, s, z, mz;
    bool surface;  // z is the surface's (SurfaceAt), not a stand-in for it
    bool object;  // that surface is an object's top
  };
  std::vector<Cand> cs;
  float lx = o.x, ly = o.y, ls = 0, lz = zc, lgrade = std::clamp(slope, -PATH_Z_GRADE, PATH_Z_GRADE), px = o.x - wx, py = o.y - wy;
  auto gather = [&](float x, float y, float z, float mz, bool surface, bool object) {
    float ds = std::hypot(x - lx, y - ly);
    if (ds < 0.05f) return;
    if (std::isfinite(z)) lgrade = std::clamp((z - lz) / std::max(ds, 0.5f), -PATH_Z_GRADE, PATH_Z_GRADE), lz = z;
    else lz += ds * lgrade;
    cs.push_back({x, y, ls + ds, z, mz, surface, object});
    px = lx, py = ly, lx = x, ly = y, ls += ds;
  };
  // a point off the driver's lines gathered with its ground: the surface, else the game's ground (at points snapped
  // to a half-metre grid, so later rounds find it in the cache), else none
  auto probed = [&](float x, float y) {
    float guess = lz + std::hypot(x - lx, y - ly) * lgrade, z = NAN;
    bool object = false, surface = SurfaceAt(x, y, guess, now, budget, z, &object);
    if (!surface) {
      P3 q{std::round(x * 2) / 2, std::round(y * 2) / 2, guess};
      if (!GroundCached(q, now, z)) {
        if (!GET_GROUND_Z_FOR_3D_COORD(q.x, q.y, q.z + PROBE_ABOVE, &z, FALSE, FALSE)) z = NAN;
        g_ground.insert_or_assign(GroundKey(q), GroundHit{z, now});
      }
    }
    gather(x, y, z, NAN, surface, object);
  };
  if (line) {
    for (size_t i = 0; i < line->size(); i++) {
      const P3 &q = (*line)[i];
      if ((q.x - o.x) * wx + (q.y - o.y) * wy <= 0.5f) continue;
      float z = q.z, carried = std::min(lz + std::hypot(q.x - lx, q.y - ly) * lgrade, q.z + SENT_RAISE);
      bool object = false, surface = SurfaceAt(q.x, q.y, std::max(q.z, carried + CARRIED_ABOVE - SURFACE_ABOVE), now, budget, z, &object);
      // the line's first point is the car's nose, at a height the driver guessed from the car's pitch, not the map's
      gather(q.x, q.y, z, i > 0 && sent ? (*sent)[i] : NAN, surface, object);
    }
  } else {
    float k = g_m.v > 1.0f ? std::clamp(g_m.yawRate / g_m.v, -0.2f, 0.2f) : 0.0f;  // 1/m, left positive
    for (float d = PATH_EXTEND_STEP; d <= front + OBST_AHEAD; d += PATH_EXTEND_STEP) {
      float th = k * d, ax = std::fabs(k) > 1e-4f ? -(1.0f - std::cos(th)) / k : 0.0f, ay = std::fabs(k) > 1e-4f ? std::sin(th) / k : d;
      float x = o.x + fx * ay + fy * ax, y = o.y + fy * ay - fx * ax;  // ax m right, ay forward of the driven point
      probed(x, y);
    }
  }
  if (ls < lead + reach) {  // on straight past the line's end
    float dx = lx - px, dy = ly - py, d = std::max(std::hypot(dx, dy), 1e-6f), x0 = lx, y0 = ly, s0 = ls, end = lead + reach + 1.0f;
    for (float s = std::min(s0 + PATH_EXTEND_STEP, end);; s = std::min(s + PATH_EXTEND_STEP, end)) {
      float x = x0 + dx / d * (s - s0), y = y0 + dy / d * (s - s0);
      probed(x, y);
      if (s >= end) break;
    }
  }
  // what is kept: the last point kept (at first the car's own), the grade the path ran at there, and the height the
  // driver sent for it (NaN: none to go by). A point is kept when it stays near the height the path's grade or the
  // driver's rise carries on to it, or when it is the surface's and the wheels roll up to it from the last point kept
  // (Rolls). Else the driver's rise or fall stands in for it, or the path's grade where the driver sent no heights.
  // Rolls: the surface between, probed every SURFACE_GRID, holds nothing sheer taller than PATH_Z_SHEER. A rise from
  // one probe to the next is sheer where it is steeper than acos(OBST_FACE) from the path's own grade (by its height
  // over that grade carried on), or where two probes running found no surface; where it is that steep in the world
  // alone, as a rock step's face up a steep trail is, only what stands steeper than acos(OBST_WALL) between the two
  // (SheerBetween). So a crest, a valley's floor, a trail's rock steps and the ledges it falls over are the road
  // whatever their change of grade, and a crate's top or a wall's, a kerb's over PATH_Z_SHEER, a bank's off a level
  // road are not. A fall is never sheer: the wheels roll off it. The surface probed on the way is the path's ground
  // between the two points (a step or a ledge between them is followed, not cut through). While a probe is still to
  // come the point is kept: a thing counts with the driver once met in two rounds, and the road must not be met in one
  constexpr float FACE_ANGLE = 0.9273f;  // acos(OBST_FACE)
  float keptZ = zc, keptS = 0, keptSent = NAN, keptX = o.x, keptY = o.y, grade = std::clamp(slope, -PATH_Z_GRADE, PATH_Z_GRADE);
  size_t keptN = p.x.size();  // the path up to the last point kept
  int fine = SURFACE_ROLL;
  std::vector<P3> between;
  std::vector<char> betweenKnown;  // each not an object's top
  auto rolls = [&](size_t i) {  // 1: they roll (between: the surface on the way), 0: not, -1: a probe still to come
    const Cand &c = cs[i];
    between.clear(), betweenKnown.clear();
    int n = std::max(static_cast<int>(std::ceil((c.s - keptS) / SURFACE_GRID - 1e-4f)), 1), gone = 0;
    if (n > 64) return 0;
    float ax = keptX, ay = keptY, az = keptZ, sheer = 0;
    for (int k = 0; k <= n; k++) {
      float t = static_cast<float>(k) / n, x = keptX + (c.x - keptX) * t, y = keptY + (c.y - keptY) * t, z = c.z, nz = 1;
      bool object = false;
      if (k < n) {
        int got = SurfaceProbe(x, y, keptZ + (c.z - keptZ) * t, now, fine, SURFACE_GRID, z, nz, &object);
        if (got < 0) return -1;
        bool found = got && nz > OBST_WALL;
        if (k == 0) {  // under the car itself its own height is a guess: the surface, where it is found
          if (found && keptS == 0) az = z;
          continue;
        }
        if (!found) {
          gone++;
          continue;
        }
      }
      float rise = z - az, run = std::hypot(x - ax, y - ay);
      if (rise > 0 && run > 1e-3f) {
        if (std::atan2(rise, run) - std::atan(grade) > FACE_ANGLE || gone > 1) {
          sheer += rise - run * grade;
        } else if (rise > run * PATH_Z_GRADE) {
          float part = SheerBetween(ax, ay, az, x, y, z, now, fine);
          if (part < 0) return -1;
          sheer += part;
        }
      }
      if (k < n) between.push_back({x, y, z}), betweenKnown.push_back(!object);
      ax = x, ay = y, az = z, gone = 0;
    }
    return sheer <= PATH_Z_SHEER ? 1 : 0;
  };
  for (size_t i = 0; i < cs.size(); i++) {
    const Cand &c = cs[i];
    float tol = PATH_Z_STEP + PATH_Z_DRIFT * (c.s - keptS), byGrade = keptZ + (c.s - keptS) * grade, z = c.z;
    float bySent = std::isfinite(keptSent) && std::isfinite(c.mz) ? keptZ + c.mz - keptSent : NAN;
    float g1 = (c.z - keptZ) / std::max(c.s - keptS, 0.5f);
    bool ok = std::fabs(z - byGrade) <= tol || std::fabs(z - bySent) <= tol;
    int roll = c.surface ? rolls(i) : 0;
    // the ground the driver judges a grade's break on (nearby.ground): the surface probed and kept, not a stand-in, an
    // object's top, nor a point kept only while the look between is still to come
    bool known = c.surface && !c.object && (ok || roll > 0);
    if (!ok && c.surface) ok = std::fabs(g1) <= PATH_Z_GRADE && roll != 0;
    if (ok) {
      if (roll > 0 && !between.empty()) {
        // the surface between stands in for the points let go on it, which lie along it: laid after them, the path
        // went back along the way (pieces facing the car, rising 2.9 to 4.1 m per metre: flag 856)
        p.x.resize(keptN), p.y.resize(keptN), p.s.resize(keptN), p.z.resize(keptN), p.known.resize(keptN);
        for (size_t k = 0; k < between.size(); k++) add(between[k].x, between[k].y, between[k].z, betweenKnown[k]);
      }
      grade = std::clamp(g1, -PATH_Z_GRADE, PATH_Z_GRADE);
      keptZ = z, keptS = c.s, keptSent = c.mz, keptX = c.x, keptY = c.y;
    } else {
      z = std::isfinite(bySent) ? bySent : byGrade;
    }
    add(c.x, c.y, z, ok && known);
    if (ok) keptN = p.x.size();
  }
  return p;
}

// [a, b] of the path in straight pieces whose chord leaves it by no more than OBST_SAG, across or in height where the
// path has its ground -> how many (cuts: their ends)
static int Pieces(const ObstPath &p, float a, float b, float *cuts) {
  int n = 0;
  cuts[0] = a;
  for (float s0 = a; s0 < b - 0.01f && n < OBST_PIECES;) {
    float s1 = b;
    for (;;) {
      float ax, ay, bx, by, za = PathZ(p, s0), zb = PathZ(p, s1);
      PathAt(p, s0, ax, ay), PathAt(p, s1, bx, by);
      float dx = bx - ax, dy = by - ay, l = std::max(std::hypot(dx, dy), 1e-3f), worst = 0;
      bool high = std::isfinite(za) && std::isfinite(zb);
      for (float s = s0 + 0.5f; s < s1; s += 0.5f) {
        float x, y;
        PathAt(p, s, x, y);
        worst = std::max(worst, std::fabs((x - ax) * dy - (y - ay) * dx) / l);
        if (high) worst = std::max(worst, std::fabs(PathZ(p, s) - za - (zb - za) * (s - s0) / (s1 - s0)));
      }
      if (worst <= OBST_SAG || s1 - s0 <= 2.0f) break;
      s1 = s0 + (s1 - s0) * 0.6f;
    }
    cuts[++n] = s1;
    s0 = s1;
  }
  cuts[n] = b;  // a part cut in OBST_PIECES has its last piece stretched to its end
  return n;
}

// the ground at a piece's two ends that its capsules are laid over: the path's, both moved alike so the chord passes as
// far over the path between as under it (a crest stands over a piece's middle, a dip under it)
// the path's sharpest bend over [a, b], 1/m, left positive: its heading over each 2 m against the 2 m after, every metre
static float PathBend(const ObstPath &p, float a, float b) {
  float most = 0;
  a = std::max(a, p.s.front());
  for (float s = a; s + 4.0f <= std::max(b, a + 4.0f) && s + 4.0f <= p.s.back(); s += 1.0f) {
    float x0, y0, x1, y1, x2, y2;
    PathAt(p, s, x0, y0), PathAt(p, s + 2.0f, x1, y1), PathAt(p, s + 4.0f, x2, y2);
    float turn = std::remainder(std::atan2(y2 - y1, x2 - x1) - std::atan2(y1 - y0, x1 - x0), 2.0f * PI) / 2.0f;
    if (std::fabs(turn) > std::fabs(most)) most = turn;
  }
  return most;
}

static void PieceGround(const ObstPath &p, float a, float b, float &za, float &zb) {
  za = PathZ(p, a), zb = PathZ(p, b);
  if (!std::isfinite(za) || !std::isfinite(zb) || b - a < 1.0f) return;
  float hi = 0, lo = 0;
  for (float s = a + 0.5f; s < b; s += 0.5f) {
    float off = PathZ(p, s) - za - (zb - za) * (s - a) / (b - a);
    hi = std::max(hi, off), lo = std::min(lo, off);
  }
  za += (hi + lo) / 2, zb += (hi + lo) / 2;
}

// each piece's latest round: where it begins along the way, the lines that met something, and its lists; and for the
// rays view the path's ground at its two ends (along the plan) with the top layer's height over it
struct ObstPiece {
  float sa = 0;
  unsigned met = 0;
  std::vector<ObstCap> caps;
  std::vector<ObstHit> found;
  bool grounded = false;
  Vector3 ends[2]{};
  float top = 0;
};
static std::array<std::array<ObstPiece, OBST_PIECES>, 2> g_obstPieces;  // near part, far part
static std::array<int, 2> g_obstCount{0, 0};

void Obstacles(double now) {
  constexpr int SIDES = 3, HEIGHTS = 2;
  static std::array<int, SIDES * HEIGHTS> tests{};  // six: under the game's ten at once
  static std::array<Vector3, SIDES * HEIGHTS> from{}, to{};
  static std::array<float, SIDES * HEIGHTS> radius{};
  static std::array<int, 2> turn{0, 0};
  static bool pending = false;
  static double next = 0;
  static int part = 0, piece = 0, round = 0;  // the round in hand: its part (0 near, 1 far), piece and number
  static float sa = 0, sb = 0, way = 0, wx = 0, wy = 1;  // its piece's ends along the way, its heading (deg left of the car's), and its way in the world
  static float pax = 0, pay = 0, plen = 1, pgrade = NAN;  // where its piece begins, its length on the level, and its capsules' rise per metre (NaN: on the car's plane)
  static ObstPath swept;  // the way it was swept along, for the ground under its hits
  static bool grounded = false;  // over the path's ground (along the plan), not on the car's plane
  static Vector3 pieceEnds[2]{};  // the path's ground at its ends
  static float top = 0;  // the top layer's middle over the ground
  Vehicle v = g_veh.handle;
  // each test's result as it comes (a result read once is gone): its status, whether it hit, where, the face, what
  static std::array<int, SIDES * HEIGHTS> status{};
  static std::array<BOOL, SIDES * HEIGHTS> hits{};
  static std::array<Vector3, SIDES * HEIGHTS> ends{}, normals{};
  static std::array<Entity, SIDES * HEIGHTS> ents{};
  if (pending) {
    bool waiting = false;
    for (int &test : tests) {
      if (!test) continue;
      size_t j = &test - tests.data();
      int result = GET_SHAPE_TEST_RESULT(test, &hits[j], &ends[j], &normals[j], &ents[j]);
      if (result == 1) {
        waiting = true;
        continue;
      }
      status[j] = result, test = 0;
    }
    if (waiting) return;
    ObstPiece fresh;
    fresh.sa = sa, fresh.grounded = grounded, fresh.ends[0] = pieceEnds[0], fresh.ends[1] = pieceEnds[1], fresh.top = top;
    // on the far part, the lines that met something facing them on the near part: what the far part meets behind
    // that is inside the ground where the road rises (a bridge's abutment under its deck), or past the thing itself.
    // A face along the way (a wall beside the body, which the near part grazes from the rear axle on) hides nothing
    unsigned nearer = 0;
    for (int k = 0; part && k < g_obstCount[0]; k++) nearer |= g_obstPieces[0][k].met;
    for (int line = 0; line < SIDES * HEIGHTS; line++) {
      BOOL hit = hits[line];
      Vector3 end = ends[line], normal = normals[line];
      Entity e = ents[line];
      int result = status[line];
      status[line] = 0;
      if (result != 2 || !v) continue;
      int ray = line / HEIGHTS * 3 + line % HEIGHTS + (part ? 10 : 0);
      Vector3 a = from[line], b = to[line], c = b;
      float u = 1.0f;
      if (hit) {
        float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z, l2 = std::max(dx * dx + dy * dy + dz * dz, 1e-6f);
        u = std::clamp(((end.x - a.x) * dx + (end.y - a.y) * dy + (end.z - a.z) * dz) / l2, 0.0f, 1.0f);
        c = Vector3{a.x + dx * u, 0, a.y + dy * u, 0, a.z + dz * u, 0};
      }
      unsigned model = 0;
      int kind = hit ? HitKind(e, now, &model) : 0;
      // what rides on the car is no hit: the capsules begin at the rear axle, so a load on the bed is met every round.
      // The capsule still ends where it met it, so nothing past it counts as swept
      if (kind && OnCar(e, v)) hit = FALSE;
      fresh.caps.push_back({a, c, radius[line], hit != FALSE, ray, round});
      if (!hit) continue;
      float along = normal.x * wx + normal.y * wy, across = std::fabs(normal.x * wy - normal.y * wx);
      if (normal.z <= OBST_FACE && across <= 2.0f * std::fabs(along)) fresh.met |= 1u << line;  // ground the capsule's underside grazed hides nothing either
      // the hit's own place along the way, not the capsule's middle's: its round end reaches its radius past the
      // piece's end, up a rock step's face whose ground is the next piece's
      float s = sa + ((end.x - pax) * wx + (end.y - pay) * wy) * (sb - sa) / plen;
      fresh.found.push_back({end, normal, kind, model, ray + (nearer >> line & 1 ? 100 : 0), round, s, way, grounded ? PathZ(swept, s) : NAN, pgrade});
    }
    if (piece < g_obstCount[part]) g_obstPieces[part][piece] = std::move(fresh);
    pending = false;
  }
  if (now < next || !v || !DOES_ENTITY_EXIST(v)) return;
  next = now + OBST_EVERY;
  Vector3 mn{}, mx{};
  GET_MODEL_DIMENSIONS(g_veh.model, &mn, &mx);
  g_obstBottom = mn.z;
  Vector3 o = GET_ENTITY_COORDS(v, TRUE);
  ObstPath path = SweepPath(o, mn.z, mx.y, -mn.y, now, g_obstPlan);
  // backwards (obstPlan 3) the way is swept from the tail, all of it as the near part; a change of way lets go of
  // every piece swept the other way, whose places no longer lie along it
  static bool backed = false;
  bool back = g_obstPlan == 3;
  float lead = back ? -mn.y : mx.y, reach = back ? OBST_REV_AHEAD : OBST_AHEAD;
  if (back != backed) {
    backed = back;
    for (int q = 0; q < 2; q++) {
      for (int k = 0; k < g_obstCount[q]; k++) g_obstPieces[q][k] = ObstPiece{};
      g_obstCount[q] = 0;
    }
  }
  {
    std::string ground;
    if (path.z.size() >= 2 && path.z.size() == path.s.size() && path.known.size() == path.z.size()) {
      char b[32];
      snprintf(b, sizeof(b), "%.2f,%.2f", path.s.front(), PATH_GROUND_STEP);
      ground = b;
      for (float s = path.s.front(); s <= path.s.back() + 1e-3f; s += PATH_GROUND_STEP) {
        float t, z = PathZ(path, s);
        size_t k = PathSeg(path, s, t);
        // a stand-in's height is a guess: a break laid against it is none the body meets (a flat carried on to
        // ground probed 0.15 m under it, a grade carried on into a ramp that is not there)
        if (!path.known[k - 1] || !path.known[k]) z = NAN;
        if (std::isfinite(z)) snprintf(b, sizeof(b), ",%.2f", z - (o.z + mn.z));
        else snprintf(b, sizeof(b), ",null");
        ground += b;
      }
    }
    g_obstGround.swap(ground);
  }
  part = back ? 0 : 1 - part;
  float cuts[OBST_PIECES + 1];
  int n = part ? Pieces(path, lead + OBST_SEG, lead + reach, cuts) : Pieces(path, -OBST_BACK, lead + std::min(OBST_SEG, reach), cuts);
  for (int k = n; k < g_obstCount[part]; k++) g_obstPieces[part][k] = ObstPiece{};  // a part in fewer pieces than before
  g_obstCount[part] = n;
  if (n < 1) return;
  piece = turn[part]++ % n;
  sa = cuts[piece], sb = cuts[piece + 1];
  round++;
  float ax, ay, bx, by, za, zb;
  PathAt(path, sa, ax, ay), PathAt(path, sb, bx, by);
  PieceGround(path, sa, sb, za, zb);
  grounded = std::isfinite(za) && std::isfinite(zb);
  // on a bend the car turns about its rear axle and its nose's outer corner swings out of the line (drive.py
  // bend_reach): the bend where its nose comes to the piece, from its driven point's place on (backwards its tail's,
  // which lies nearer the rear axle and swings out less)
  float bend = std::clamp(PathBend(path, sa - lead, sb), -OBST_BEND_K, OBST_BEND_K), out = 0;
  if (std::fabs(bend) > 1e-3f) {
    float ro = 1.0f / std::fabs(bend), ri = std::sqrt(std::max(ro * ro - OBST_LR * OBST_LR, 0.01f)), half = (mx.x - mn.x) / 2;
    out = std::max(std::hypot(ri + half, back ? lead - OBST_LR : lead + OBST_LR) - ro - half, 0.0f);
  }
  pieceEnds[0] = Vector3{ax, 0, ay, 0, PathZ(path, sa), 0}, pieceEnds[1] = Vector3{bx, 0, by, 0, PathZ(path, sb), 0};
  swept = std::move(path);
  wx = (bx - ax) / std::max(std::hypot(bx - ax, by - ay), 1e-3f), wy = (by - ay) / std::max(std::hypot(bx - ax, by - ay), 1e-3f);
  pax = ax, pay = ay, plen = std::max(std::hypot(bx - ax, by - ay), 1e-3f), pgrade = grounded ? (zb - za) / plen : NAN;
  // as high over the piece's ground square to it as over level ground: straight up by that much more
  float tip = grounded ? std::hypot(1.0f, pgrade) : 1.0f;
  // in the car's frame, on its floor's plane: the piece's ends and the way across it
  Vector3 la = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(v, ax, ay, o.z), lb = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(v, bx, by, o.z);
  float dx = lb.x - la.x, dy = lb.y - la.y, dl = std::max(std::hypot(dx, dy), 1e-3f);
  dx /= dl, dy /= dl;
  way = std::atan2(-dx, dy) / DEG;
  static bool told = false;
  // three capsules side by side reach OBST_WIDEN past either side, and on a bend past how far its outer corner swings
  // out (out: right on a left bend); two layers of them from OBST_LOW to OBST_TOP under the roof
  float lo = mn.x - OBST_WIDEN - (bend < 0 ? out : 0), hi = mx.x + OBST_WIDEN + (bend > 0 ? out : 0);
  float r = (hi - lo) / 6, layer = (mx.z - OBST_TOP - mn.z - OBST_LOW) / 4;
  r = std::max(r, layer);
  top = (mx.z - OBST_TOP - r - mn.z) * tip;
  int k = 0;
  for (float side : {lo + r, (lo + hi) / 2, hi - r})
    for (float z : {mn.z + OBST_LOW + r, mx.z - OBST_TOP - r}) {
      // side m right of the car's middle, across the piece's own way (dy, -dx is its right; wy, -wx in the world); as
      // high over the path's ground at each end as over the car's bottom, else on the car's plane
      Vector3 a, b;
      if (grounded) {
        a = Vector3{ax + wy * side, 0, ay - wx * side, 0, za + (z - mn.z) * tip, 0}, b = Vector3{bx + wy * side, 0, by - wx * side, 0, zb + (z - mn.z) * tip, 0};
        float l = std::sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y) + (b.z - a.z) * (b.z - a.z));
        if (l > r + 0.1f) a = Vector3{a.x + (b.x - a.x) / l * r, 0, a.y + (b.y - a.y) / l * r, 0, a.z + (b.z - a.z) / l * r, 0};  // begun its radius on
      } else {
        a = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(v, la.x + dy * side, la.y - dx * side, z), b = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(v, lb.x + dy * side, lb.y - dx * side, z);
      }
      from[k] = a, to[k] = b, radius[k] = r;
      tests[k] = START_SHAPE_TEST_CAPSULE(a.x, a.y, a.z, b.x, b.y, b.z, r, OBST_FLAGS, v, OBST_OPTIONS);
      if (!tests[k++] && !told) {
        told = true;
        Log("obstacle rays: a probe did not start (too many at once?): that line is blind");
      }
    }
  pending = true;
}

// the pieces' latest hits and capsules as the nearby block gives them, in the car's frame as it stands now (a piece is
// swept again only every few rounds round a tight bend: its places are kept in the world meanwhile) -> the hits' list,
// with g_obstRise, g_obstRays and g_obstSwept
std::string ObstNearby(Vehicle v) {
  std::string hits, rise, rays, swept;
  if (!v) return hits;
  Vector3 o = GET_ENTITY_COORDS(v, TRUE);
  float h = g_m.heading * DEG, fx = -std::sin(h), fy = std::cos(h), base = o.z + g_obstBottom;
  auto rel = [&](const Vector3 &p, float &x, float &y) { x = (p.x - o.x) * fy - (p.y - o.y) * fx, y = (p.x - o.x) * fx + (p.y - o.y) * fy; };
  char buf[220], g[16], gr[16];
  auto add = [&](std::string &s) { s += s.empty() ? buf + 1 : buf; };  // each written with a leading comma
  for (int q = 0; q < 2; q++)
    for (int k = 0; k < g_obstCount[q]; k++) {
      const ObstPiece &pc = g_obstPieces[q][k];
      for (const ObstCap &c : pc.caps) {
        float ax, ay, cx, cy;
        rel(c.a, ax, ay), rel(c.b, cx, cy);
        snprintf(buf, sizeof(buf), ",[%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d]", ax, ay, cx, cy, c.r, c.ray, c.round);
        add(swept);
      }
      for (const ObstHit &f : pc.found) {
        float rx, ry;  // level, as the capsules: the car's own frame tips with its pitch, and up a 35 % slope put a hit 10-20 % further on
        rel(f.p, rx, ry);
        if (std::isfinite(f.ground)) snprintf(g, sizeof(g), "%.2f", f.ground - base);
        else snprintf(g, sizeof(g), "null");
        if (std::isfinite(f.grade)) snprintf(gr, sizeof(gr), "%.2f", f.grade);
        else snprintf(gr, sizeof(gr), "null");
        snprintf(buf, sizeof(buf), ",[%.2f,%.2f,%.2f,%d,%u,%.2f,%.2f,%.2f,%d,%.1f,%d,%.0f,%s,%s]", rx, ry, f.p.z - base, f.kind, f.model,
                 f.n.x * std::cos(h) + f.n.y * std::sin(h), -f.n.x * std::sin(h) + f.n.y * std::cos(h), f.n.z, f.ray, f.s, f.round, f.way, g, gr);
        add(rays);
        if (f.ray >= 100 || f.n.z < -OBST_FACE) continue;  // behind a nearer hit, or a thing's underside
        if (f.n.z > OBST_FACE) {
          snprintf(buf, sizeof(buf), ",[%.1f,%.1f,%.2f,%s]", rx, ry, f.p.z - base, g);
          add(rise);
          continue;
        }
        snprintf(buf, sizeof(buf), ",[%.1f,%.1f]", rx, ry);
        add(hits);
      }
    }
  g_obstRise.swap(rise), g_obstRays.swap(rays), g_obstSwept.swap(swept);
  return hits;
}

// the rays view's legend, over its status lines at the screen's right: a swatch of each colour with what it shows
void DrawRaysLegend() {
  if (g_shot.on && g_shot.hud) return;
  const KindStyle &fw = StyleOf('V'), &bw = StyleOf('v');
  const std::pair<Rgb, const char *> rows[] = {
      {RAYS_CLEAR, "capsule, clear"},
      {RAYS_MET, "capsule, met something: ends there"},
      {RAYS_GROUND, "a piece's end, up from the plan's ground"},
      {HIT_MAP, "hit on the map (ball; tick: its face's normal)"},
      {HIT_OBJECT, "hit on an object"},
      {HIT_VEHICLE, "hit on a vehicle"},
      {SAID_THING, "driver: a thing in the way"},
      {SAID_LIP, "driver: a lip or overhead, not a thing"},
      {SAID_SIDE, "driver: a face along the way, passed close"},
      {SAID_ROUND, "driver: steering round it (big ball, raised)"},
      {{fw.r, fw.g, fw.b}, "plan: moved over while steering round"},
      {{bw.r, bw.g, bw.b}, "plan backwards"},
  };
  constexpr float STEP = 0.022f;
  float y = 0.60f - STEP * static_cast<float>(std::size(rows));
  for (const auto &[c, label] : rows) {
    DRAW_RECT(0.979f, y + 0.011f, 0.008f, 0.014f, c.r, c.g, c.b, 255, FALSE);
    DrawText(label, 0.970f, y, 0.30f, 235, 235, 235);
    y += STEP;
  }
}

// the drivable view's treatments by raydbg's ob letter (drivable.py CODE), and the plan's line kind each thing's outline
// and each layer's edge come in (drivable.py DRAW), for the labels and the legend
struct RayTreat {
  char code, kind;
  const char *words;
};
constexpr RayTreat RAY_TREATS[] = {
    {'s', 'D', "stopped for"}, {'w', 'D', "waiting to go round"}, {'h', 'D', "in the way"}, {'r', 'R', "gone round"},
    {'a', 'M', "soft: avoided"}, {'c', 'w', "passed close"}, {'o', 'S', "driven over"}, {'v', 'S', "soft: driven over"},
    {'g', 'y', "gate"}, {'t', 'j', "watched"}, {'1', 'z', "seen once"},
};
constexpr std::pair<char, const char *> RAY_LAYERS[] = {
    {'n', "layer 1: the lane's own band"}, {'C', "layer 2: a lane the same way"}, {'K', "layer 2: a lane the other way"},
    {'p', "layer 2: road to the kerb"}, {'b', "layer 3: past the kerb, last resort"},
};

// the drivable view's legend, over the rays view's (DrawRaysLegend), while the driver sends it
void DrawViewLegend(float bottom) {
  if (g_shot.on && g_shot.hud) return;
  constexpr float STEP = 0.022f;
  float y = bottom - STEP * static_cast<float>(std::size(RAY_LAYERS) + std::size(RAY_TREATS) - 3);  // the three stops share a row, as do the two driven over
  auto row = [&](char kind, const std::string &label) {
    const KindStyle &s = StyleOf(kind);
    DRAW_RECT(0.979f, y + 0.011f, 0.008f, 0.014f, s.r, s.g, s.b, 255, FALSE);
    DrawText(label, 0.970f, y, 0.30f, 235, 235, 235);
    y += STEP;
  };
  for (const auto &[kind, label] : RAY_LAYERS) row(kind, label);
  row('D', "stopped for, waiting to go round, in the way");
  for (const RayTreat &t : RAY_TREATS)
    if (t.kind != 'D' && t.code != 'o') row(t.kind, t.code == 'v' ? "driven over (a lip; soft: a bin bag)" : t.words);
}

// The overlay's rays view (the debug key's last level): each capsule of each piece's latest round as two side lines
// and a ring at each end, at its height (green clear, red where it met something, ending there), with a post at each
// piece's ends up from the plan's ground where they follow it; each hit as a small ball by what it is (white the map,
// magenta an object, blue a vehicle) with a tick 0.4 m along its surface's normal; and what the driver made of the hits
// (raydbg): red a thing counted, yellow a lip, grey a face along the way, orange what the way round is chosen against;
// the way round in words, and a legend; the drivable view's things labelled with their treatment, near the camera
void DrawRays(double now) {
  for (int q = 0; q < 2; q++)
    for (int k = 0; k < g_obstCount[q]; k++) {
      const ObstPiece &o = g_obstPieces[q][k];
      if (o.grounded)
        for (const Vector3 &e : o.ends) DRAW_LINE(e.x, e.y, e.z, e.x, e.y, e.z + o.top, RAYS_GROUND.r, RAYS_GROUND.g, RAYS_GROUND.b, 255);
      for (const ObstCap &c : o.caps) {
        const Rgb &col = c.hit ? RAYS_MET : RAYS_CLEAR;
        int r = col.r, g = col.g, b = col.b;
        float dx = c.b.x - c.a.x, dy = c.b.y - c.a.y, l = std::max(std::hypot(dx, dy), 1e-3f), nx = -dy / l * c.r, ny = dx / l * c.r;
        DRAW_LINE(c.a.x + nx, c.a.y + ny, c.a.z, c.b.x + nx, c.b.y + ny, c.b.z, r, g, b, 255);
        DRAW_LINE(c.a.x - nx, c.a.y - ny, c.a.z, c.b.x - nx, c.b.y - ny, c.b.z, r, g, b, 255);
        for (const Vector3 &e : {c.a, c.b})
          for (int s = 0; s < 8; s++) {
            float t0 = s * PI / 4, t1 = (s + 1) * PI / 4;
            DRAW_LINE(e.x + c.r * std::cos(t0), e.y + c.r * std::sin(t0), e.z, e.x + c.r * std::cos(t1), e.y + c.r * std::sin(t1), e.z, r, g, b, 255);
          }
      }
      for (const ObstHit &h : o.found) {
        const Rgb &col = h.kind == 3 ? HIT_OBJECT : h.kind == 2 ? HIT_VEHICLE : h.kind == 1 ? HIT_PED : HIT_MAP;
        int r = col.r, g = col.g, b = col.b;
        DRAW_MARKER(28, h.p.x, h.p.y, h.p.z, 0, 0, 0, 0, 0, 0, 0.08f, 0.08f, 0.08f, r, g, b, 230, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
        DRAW_LINE(h.p.x, h.p.y, h.p.z, h.p.x + h.n.x * 0.4f, h.p.y + h.n.y * 0.4f, h.p.z + h.n.z * 0.4f, r, g, b, 255);
      }
    }
  DrawRaysLegend();
  DrawText(g_obstPlan == 3 ? "rays along the plan backwards, over its surface" : g_obstPlan == 2 ? "rays along the way ahead, over its surface" : g_obstPlan ? "rays along the plan, over its surface" : "rays along the arc, over its surface", 0.985f, 0.62f, 0.33f, 200, 200, 255);
  if (now - g_rayDbg.t > PLAN_STALE) return;
  if (!g_rayDbg.obs.empty()) {
    DrawViewLegend(0.60f - 0.022f * 12);  // above the rays view's own twelve rows
    constexpr float LABEL_M = 40.0f;
    Vector3 cam = GET_FINAL_RENDERED_CAM_COORD();
    for (const auto &[p, code] : g_rayDbg.obs) {
      if (code == '-' || std::hypot(p.x - cam.x, p.y - cam.y, p.z - cam.z) > LABEL_M) continue;
      const RayTreat *t = nullptr;
      for (const RayTreat &r : RAY_TREATS)
        if (r.code == code) t = &r;
      if (!t) continue;
      const KindStyle &s = StyleOf(t->kind);
      SET_DRAW_ORIGIN(p.x, p.y, p.z + 1.2f, 0);
      SET_TEXT_FONT(4);
      SET_TEXT_SCALE(0.32f, 0.32f);
      SET_TEXT_COLOUR(s.r, s.g, s.b, 255);
      SET_TEXT_OUTLINE();
      SET_TEXT_WRAP(0.0f, 1.0f);
      SET_TEXT_JUSTIFICATION(0);
      BEGIN_TEXT_COMMAND_DISPLAY_TEXT("STRING");
      ADD_TEXT_COMPONENT_SUBSTRING_PLAYER_NAME(t->words);
      END_TEXT_COMMAND_DISPLAY_TEXT(0.0f, 0.0f, 0);
      CLEAR_DRAW_ORIGIN();
    }
  }
  for (const auto &[kind, pts] : g_rayDbg.marks) {
    const Rgb &col = kind == 'L' ? SAID_LIP : kind == 'S' ? SAID_SIDE : kind == 'A' ? SAID_ROUND : SAID_THING;
    float size = kind == 'A' ? 0.30f : 0.18f;
    for (const P3 &p : pts) DRAW_MARKER(28, p.x, p.y, p.z + (kind == 'A' ? 0.35f : 0.0f), 0, 0, 0, 0, 0, 0, size, size, size, col.r, col.g, col.b, 200, FALSE, FALSE, 2, FALSE, nullptr, nullptr, FALSE);
  }
  if (!g_rayDbg.txt.empty()) DrawText("rays: " + g_rayDbg.txt, 0.985f, 0.645f, 0.35f, 255, 200, 120);
}

// the vehicles around the car, as "nearby":{"dims":[our model's min x, max x, min y, max y], "ahead":NEARBY_AHEAD,
// "side":NEARBY_SIDE_AHEAD, "v":[[x, y, heading, vx, vy, min x, max x, min y, max y, driven], ...], "p":[[x, y, vx, vy, z],
// ...]}: each vehicle's origin (m right and forward of ours), heading (deg left of ours), velocity (m/s right and forward,
// in our frame), its model's bounds (m, in its own frame), whether anyone is in its driver's seat, its entity handle (the
// same while it exists, for the bridge's tracking) and whether it waits at a red light (or queues behind one, as the AI
// counts it: IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS); each pedestrian on
// foot's place, velocity and world height (its middle, about a metre up), within NEARBY_PED_*; "obst":[[x, y], ...], "obstAhead":OBST_AHEAD: Obstacles' hits;
// "rise":[[x, y, h, g], ...]: its hits on ground that faces up; "rays":[[x, y, h, kind, model, nx, ny, nz, ray, s, round,
// way, g], ...]: every hit with what was hit and how its surface faces; "swept":[[x0, y0, x1, y1, r, ray, round], ...]: what
// each capsule looked at; "obstPlan": 2 while they sweep the way ahead the driver sends, 1 its plan line, 0 the car's arc;
// "objs": the props of the game's object pool round the car (ObjsNearby); each driven vehicle's 13th field is the game
// AI's own plan for it (AiPlan), 0 where it is not read; then [world x, y, z, local min z, local max z].
std::string ObjsNearby(double now, const Vector3 &at);
bool LightCopy(void *dst, uintptr_t src, size_t n);

// The game AI's plan for a vehicle, read from the vehicle's memory (offsets of the 15 Sep build, checked live 9 Dec):
// its AI object at vehicle+0xC10; there +0x918 the junction node it is at or coming to, +0x924 the node it leaves that
// junction by (u16 region | u16 index << 16), +0x9a0 its turn there (1 ahead, 2 right, 4 left, 8 not known), +0x9a8
// the junction's light command for it (1 stop, 2 amber, 3..6 go), u16 +0x2e8 how many nodes its route window holds
// and +0x2f0 that window: up to 14 road nodes 0x30 apart, (x, y, z) first, those just passed included. Read only where
// the exe's code at three places still uses those offsets (AiBuildOk).
bool AiBuildOk() {
  static int ok = -1;
  if (ok < 0) {
    static const struct { uintptr_t rva; uint8_t b[7]; } want[] = {{0xf4eee0, {0x48, 0x8b, 0x89, 0xe8, 0x08, 0x00, 0x00}},   // mov rcx, [rcx+0x8e8]
                                                                  {0x16371a6, {0x48, 0x8b, 0x81, 0x10, 0x0c, 0x00, 0x00}},  // mov rax, [rcx+0xc10]
                                                                  {0xf47c2f, {0x0f, 0xb7, 0xa9, 0xe8, 0x02, 0x00, 0x00}}};  // movzx ebp, word [rcx+0x2e8]
    uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    ok = 1;
    for (const auto &w : want) {
      uint8_t got[32];
      bool found = false;
      if (LightCopy(got, base + w.rva - 8, sizeof(got)))
        for (size_t i = 0; i + sizeof(w.b) <= sizeof(got) && !found; i++) found = !std::memcmp(got + i, w.b, sizeof(w.b));
      ok &= found ? 1 : 0;
    }
    Log(std::string("ai plan: the exe ") + (ok ? "matches the 15 Sep build: read" : "is another build: not read"));
  }
  return ok == 1;
}

// {"j":[region, index] or null, "x":[region, index] or null, "t":turn, "l":light command, "r":[[x, y], ...]}: the plan
// as AiBuildOk says, with "r" the route window's next AI_PLAN_PTS nodes from the one the vehicle is at or coming to; "0"
// where it can't be read
constexpr int AI_PLAN_PTS = 4;
std::string AiPlan(Vehicle v, const Vector3 &q) {
  using BaseFn = uint8_t *(*)(int);
  static auto base = reinterpret_cast<BaseFn>(GetProcAddress(GetModuleHandleW(L"ScriptHookV.dll"), "?getScriptHandleBaseAddress@@YAPEAEH@Z"));
  if (!base || !AiBuildOk()) return "0";
  uint8_t *veh = base(v);
  uintptr_t ai = 0;
  uint8_t f[0x9ac - 0x918], w[2 + 14 * 0x30 + 6];
  if (!veh || !LightCopy(&ai, reinterpret_cast<uintptr_t>(veh) + 0xC10, sizeof(ai)) || !ai || !LightCopy(f, ai + 0x918, sizeof(f)) ||
      !LightCopy(w, ai + 0x2e8, sizeof(w)))
    return "0";
  auto at = [](const uint8_t *p, size_t off) { uint32_t x; std::memcpy(&x, p + off, 4); return x; };
  uint32_t jn = at(f, 0), ex = at(f, 0x924 - 0x918);
  int turn = static_cast<int>(at(f, 0x9a0 - 0x918)), light = static_cast<int>(at(f, 0x9a8 - 0x918));
  uint16_t n;
  std::memcpy(&n, w, 2);
  n = std::min<uint16_t>(n, 14);
  float pts[14][3];
  for (int i = 0; i < n; i++) std::memcpy(pts[i], w + 8 + i * 0x30, 12);
  // the node it is at or coming to: the nearest, or the one after it once that is behind it
  int k = -1;
  float best = 1e9f;
  for (int i = 0; i < n; i++) {
    float d = std::hypot(pts[i][0] - q.x, pts[i][1] - q.y);
    if (std::isfinite(d) && d < best) best = d, k = i;
  }
  if (k >= 0 && k + 1 < n && (pts[k][0] - q.x) * (pts[k + 1][0] - pts[k][0]) + (pts[k][1] - q.y) * (pts[k + 1][1] - pts[k][1]) < 0) k++;
  auto node = [](uint32_t a) { return (a & 0xffff) == 0xffff ? std::string("null") : "[" + std::to_string(a & 0xffff) + "," + std::to_string(a >> 16) + "]"; };
  char b[64];
  std::string r;
  for (int i = std::max(k, 0); k >= 0 && best < 60.0f && i < n && i < k + AI_PLAN_PTS; i++) {
    snprintf(b, sizeof(b), "%s[%.1f,%.1f]", r.empty() ? "" : ",", pts[i][0], pts[i][1]);
    r += b;
  }
  return "{\"j\":" + node(jn) + ",\"x\":" + node(ex) + ",\"t\":" + std::to_string(turn) + ",\"l\":" + std::to_string(light) + ",\"r\":[" + r + "]}";
}

std::string Nearby(double now) {
  static std::string out;
  static double next = 0;
  if (now < next || !g_veh.handle) return out;
  next = std::max(next + 0.1, now + 0.09);
  static VehicleHandles handles;
  int count = AllVehicles(handles);
  static std::unordered_map<Hash, std::pair<Vector3, Vector3>> bounds;
  auto boundsOf = [](Hash model) {
    auto it = bounds.find(model);
    if (it == bounds.end()) {
      Vector3 mn{}, mx{};
      GET_MODEL_DIMENSIONS(model, &mn, &mx);
      it = bounds.emplace(model, std::make_pair(mn, mx)).first;
    }
    return it->second;
  };
  auto num = [](float v) {
    char buf[16];
    snprintf(buf, sizeof(buf), "%.1f", std::isfinite(v) ? v : 0.0f);
    return std::string(buf);
  };
  Vector3 p = GET_ENTITY_COORDS(g_veh.handle, TRUE);
  float heading = GET_ENTITY_HEADING(g_veh.handle), h = heading * DEG;
  float far2 = std::max(NEARBY_BEHIND * NEARBY_BEHIND + NEARBY_SIDE * NEARBY_SIDE, NEARBY_AHEAD * NEARBY_AHEAD + NEARBY_SIDE_AHEAD * NEARBY_SIDE_AHEAD);
  auto [ownMin, ownMax] = boundsOf(g_veh.model);
  std::string list;
  for (int i = 0; i < count; i++) {
    Vehicle v = handles[i];
    if (v == g_veh.handle || !DOES_ENTITY_EXIST(v) || OnCar(v, g_veh.handle)) continue;  // (a trailer it tows, a car on its bed: the car's own)
    Vector3 q = GET_ENTITY_COORDS(v, TRUE);
    float dx = q.x - p.x, dy = q.y - p.y;
    if (dx * dx + dy * dy > far2) continue;
    Vector3 rel = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(g_veh.handle, q.x, q.y, q.z);
    if (std::fabs(rel.x) > (rel.y > 0 ? NEARBY_SIDE_AHEAD : NEARBY_SIDE) || rel.y < -NEARBY_BEHIND || rel.y > NEARBY_AHEAD ||
        std::fabs(rel.z) > NEARBY_LEVEL)
      continue;
    // headings are counterclockwise from north: right is (cos h, sin h), forward (-sin h, cos h)
    Vector3 vel = GET_ENTITY_VELOCITY(v);
    float vx = vel.x * std::cos(h) + vel.y * std::sin(h), vy = -vel.x * std::sin(h) + vel.y * std::cos(h);
    auto [mn, mx] = boundsOf(GET_ENTITY_MODEL(v));
    Ped driver = GET_PED_IN_VEHICLE_SEAT(v, -1, FALSE);
    bool driven = driver && DOES_ENTITY_EXIST(driver) && !IS_PED_DEAD_OR_DYING(driver, TRUE);
    if (!list.empty()) list += ",";
    const float yaw = GET_ENTITY_HEADING(v);
    const Vector3 rotation = GET_ENTITY_ROTATION(v, 2);
    list += "[" + num(rel.x) + "," + num(rel.y) + "," + num(WrapDeg(yaw - heading)) + "," + num(vx) + "," + num(vy) + "," +
            num(mn.x) + "," + num(mx.x) + "," + num(mn.y) + "," + num(mx.y) + "," + (driven ? "1" : "0") + "," + std::to_string(v) + "," +
            (driven && IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS(v) ? "1" : "0") + "," + (driven ? AiPlan(v, q) : std::string("0")) +
            ",[" + Num(q.x) + "," + Num(q.y) + "," + Num(q.z) + "," + num(mn.z) + "," + num(mx.z) + "," +
            num(yaw) + "," + Num(vel.x) + "," + Num(vel.y) + "," + num(rotation.y) + "," + num(rotation.x) + "]]";
  }
  static VehicleHandles peds;
  count = AllPeds(peds);
  Ped player = PLAYER_PED_ID();
  float pedFar2 = NEARBY_PED_AHEAD * NEARBY_PED_AHEAD + NEARBY_PED_SIDE * NEARBY_PED_SIDE;
  std::string pedList;
  for (int i = 0; i < count; i++) {
    Ped ped = peds[i];
    if (ped == player || !DOES_ENTITY_EXIST(ped) || IS_PED_DEAD_OR_DYING(ped, TRUE) || IS_PED_IN_ANY_VEHICLE(ped, FALSE)) continue;
    Vector3 q = GET_ENTITY_COORDS(ped, TRUE);
    float dx = q.x - p.x, dy = q.y - p.y;
    if (dx * dx + dy * dy > pedFar2) continue;
    Vector3 rel = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(g_veh.handle, q.x, q.y, q.z);
    if (std::fabs(rel.x) > NEARBY_PED_SIDE || rel.y < -NEARBY_PED_BEHIND || rel.y > NEARBY_PED_AHEAD || std::fabs(rel.z) > NEARBY_LEVEL)
      continue;
    Vector3 vel = GET_ENTITY_VELOCITY(ped);
    float vx = vel.x * std::cos(h) + vel.y * std::sin(h), vy = -vel.x * std::sin(h) + vel.y * std::cos(h);
    if (!pedList.empty()) pedList += ",";
    pedList += "[" + num(rel.x) + "," + num(rel.y) + "," + num(vx) + "," + num(vy) + "," + num(q.z) + ",[" +
               std::to_string(ped) + "," + Num(q.x) + "," + Num(q.y) + "," + Num(q.z) + "," +
               num(GET_ENTITY_HEADING(ped)) + "," + Num(vel.x) + "," + Num(vel.y);
    if (!IS_PED_HUMAN(ped)) {
      static const Hash birds[] = {GET_HASH_KEY("A_C_CROW"), GET_HASH_KEY("A_C_PIGEON"), GET_HASH_KEY("A_C_SEAGULL"),
                                   GET_HASH_KEY("A_C_CORMORANT"), GET_HASH_KEY("A_C_CHICKENHAWK"), GET_HASH_KEY("A_C_HEN")};
      const Hash model = GET_ENTITY_MODEL(ped);
      const auto [mn, mx] = boundsOf(model);
      const bool bird = std::find(std::begin(birds), std::end(birds), model) != std::end(birds);
      pedList += std::string(bird ? ",2,[" : ",1,[") + Num(mn.x) + "," + Num(mx.x) + "," + Num(mn.y) + "," +
                 Num(mx.y) + "," + Num(mn.z) + "," + Num(mx.z) + "]";
    }
    pedList += "]]";
  }
  char sampleTime[32];
  snprintf(sampleTime, sizeof(sampleTime), "%.3f", now);
  out = std::string("\"nearby\":{\"t\":") + sampleTime + ",\"dims\":[" + num(ownMin.x) + "," + num(ownMax.x) + "," + num(ownMin.y) + "," + num(ownMax.y) + "],\"ahead\":" +
        num(NEARBY_AHEAD) + ",\"side\":" + num(NEARBY_SIDE_AHEAD) + ",\"v\":[" + list + "],\"p\":[" + pedList + "],\"obst\":[" +
        ObstNearby(g_veh.handle) + "],\"obstAhead\":" + num(OBST_AHEAD) + ",\"rise\":[" + g_obstRise + "],\"rays\":[" + g_obstRays + "],\"swept\":[" + g_obstSwept + "],\"ground\":[" + g_obstGround + "],\"obstPlan\":" + std::to_string(g_obstPlan) + ",\"objs\":[" + ObjsNearby(now, p) + "]}";
  return out;
}

// The clocks a traffic light's cycle could run on, read each tick, as "clock":{t (this tick's `now`, to the ms),
// gameTimer (GET_GAME_TIMER, ms), frame (GET_FRAME_COUNT), sim (s of GET_FRAME_TIME added up since `since`, the `now`
// this core first ticked at: it starts again when the core reloads), date [year, month, day] and time [hour, minute,
// second] of the game's own clock}
std::string ClockState(double now) {
  static double since = now, sim = 0;
  sim += GET_FRAME_TIME();
  char buf[320];
  snprintf(buf, sizeof(buf),
           "\"clock\":{\"t\":%.3f,\"gameTimer\":%d,\"frame\":%d,\"sim\":%.3f,\"since\":%.3f,\"date\":[%d,%d,%d],\"time\":[%d,%d,%d],"
           "\"net\":%d,\"netAcc\":%d,\"netStarted\":%d,\"real\":%d}",
           now, GET_GAME_TIMER(), GET_FRAME_COUNT(), sim, since, GET_CLOCK_YEAR(), GET_CLOCK_MONTH(), GET_CLOCK_DAY_OF_MONTH(),
           GET_CLOCK_HOURS(), GET_CLOCK_MINUTES(), GET_CLOCK_SECONDS(), GET_NETWORK_TIME(), GET_NETWORK_TIME_ACCURATE(),
           HAS_NETWORK_TIME_STARTED() ? 1 : 0, GET_REAL_WORLD_TIME());
  return buf;
}

// The driven vehicles within WITNESS_M of the player, on foot or in a car, as the light logger (lightlog.py) follows
// them: "witness":{t, gameTimer (when they were read), "v":[[handle, x, y, z, heading, speed, waits at a red light], ...]}
// in world coordinates. The light a car waits at turns green as its flag clears.
constexpr float WITNESS_M = 150.0f;

std::string Witness(double now) {
  static std::string out;
  static double next = 0;
  if (now < next) return out;
  next = now + 0.1;
  Ped player = PLAYER_PED_ID();
  Vehicle own = IS_PED_IN_ANY_VEHICLE(player, FALSE) ? GET_VEHICLE_PED_IS_IN(player, FALSE) : 0;
  Vector3 p = GET_ENTITY_COORDS(player, TRUE);
  static VehicleHandles handles;
  int count = AllVehicles(handles);
  std::string list;
  for (int i = 0; i < count; i++) {
    Vehicle v = handles[i];
    if (v == own || !DOES_ENTITY_EXIST(v)) continue;
    Vector3 q = GET_ENTITY_COORDS(v, TRUE);
    float dx = q.x - p.x, dy = q.y - p.y;
    if (dx * dx + dy * dy > WITNESS_M * WITNESS_M) continue;
    Ped driver = GET_PED_IN_VEHICLE_SEAT(v, -1, FALSE);
    if (!driver || !DOES_ENTITY_EXIST(driver) || IS_PED_DEAD_OR_DYING(driver, TRUE)) continue;
    const Vector3 rotation = GET_ENTITY_ROTATION(v, 2), velocity = GET_ENTITY_VELOCITY(v);
    char buf[208];
    snprintf(buf, sizeof(buf), "%s[%d,%.2f,%.2f,%.2f,%.1f,%.2f,%d,[%.1f,%.1f,%.2f,%.2f]]", list.empty() ? "" : ",",
             v, q.x, q.y, q.z, GET_ENTITY_HEADING(v), GET_ENTITY_SPEED(v), IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS(v) ? 1 : 0,
             rotation.x, rotation.y, velocity.x, velocity.y);
    list += buf;
  }
  char head[80];
  snprintf(head, sizeof(head), "\"witness\":{\"t\":%.3f,\"gameTimer\":%d,\"v\":[", now, GET_GAME_TIMER());
  out = head + list + "]}";
  return out;
}

// *** the traffic lights' state, read from the game's own junction objects ***
//
// The game keeps no colour per light. It has up to LIGHT_SLOTS junction objects, for the junctions near the player or
// near traffic, and its drawing and its traffic work each light out from them every frame. A junction with a light
// template has a phase and the seconds left in it, and each entrance the phase it is green in; a plain one runs on the
// game's clock, its two crossing directions taking the halves of a 25 s cycle (42.5 s with a pedestrian phase). The
// junction array, the clock and the path regions (for a plain entrance's direction) are found by the code that uses
// them, so a game update only needs these bytes to still match.

constexpr int LIGHT_SLOTS = 128, LIGHT_ENTRANCES = 16, LIGHT_PHASES = 40, LIGHT_REGIONS = 0x400;
constexpr size_t JUNCTION_SIZE = 0x890, ENTRANCE_SIZE = 0x30, PATH_NODE_SIZE = 0x28;
constexpr float LIGHT_AMBER_S = 2.5f;  // a green is shown amber for the last of its phase
constexpr float LIGHT_EXTEND_S = 3.0f;  // a phase nobody waited for is run on this long, once, while a pedestrian crosses
enum { LIGHT_NONE = 0, LIGHT_RED = 1, LIGHT_AMBER = 2, LIGHT_GREEN = 3 };  // as the game's own light function numbers them

struct LightGlobals {
  bool looked = false;
  std::string why;  // why nothing is read; empty when all three were found
  const uint8_t *junctions = nullptr;  // CJunction[LIGHT_SLOTS]
  const uint32_t *clock = nullptr;     // ms
  const uintptr_t *regions = nullptr;  // CPathRegion*[LIGHT_REGIONS]
} g_lightGlobals;

// the one place every match of a pattern ("48 8B ? ?") in the game's image points at, through the rip-relative offset
// `at` bytes into the match; 0 with no match, or with matches that point at different places
uintptr_t LightSigTarget(const char *pattern, size_t at) {
  std::vector<int> bytes;
  for (const char *p = pattern; *p;) {
    if (*p == ' ') { p++; continue; }
    if (*p == '?') { bytes.push_back(-1); p++; continue; }
    bytes.push_back(static_cast<int>(std::strtoul(p, const_cast<char **>(&p), 16)));
  }
  auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
  auto nt = reinterpret_cast<IMAGE_NT_HEADERS *>(base + reinterpret_cast<IMAGE_DOS_HEADER *>(base)->e_lfanew);
  uint8_t *end = base + nt->OptionalHeader.SizeOfImage;
  uintptr_t found = 0;
  for (uint8_t *region = base; region < end;) {
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(region, &mbi, sizeof(mbi))) break;
    uint8_t *next = static_cast<uint8_t *>(mbi.BaseAddress) + mbi.RegionSize;
    if (mbi.State == MEM_COMMIT && !(mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS))) {
      size_t n = static_cast<size_t>(std::min(next, end) - region);
      for (size_t i = 0; i + bytes.size() <= n && i + at + 4 <= n; i++) {
        if (region[i] != bytes[0]) continue;
        size_t j = 1;
        while (j < bytes.size() && (bytes[j] < 0 || region[i + j] == bytes[j])) j++;
        if (j < bytes.size()) continue;
        int32_t rel;
        std::memcpy(&rel, region + i + at, 4);
        uintptr_t target = reinterpret_cast<uintptr_t>(region + i + at + 4) + rel;
        if (found && target != found) return 0;
        found = target;
      }
    }
    region = next;
  }
  return found;
}

// whether n bytes at p are data of the game's exe: in one of its writable sections that isn't code, and readable (the
// game's whole image is mapped executable and writable, so the pages' own protection doesn't tell data from code)
bool LightExeData(uintptr_t p, size_t n) {
  auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
  auto nt = reinterpret_cast<IMAGE_NT_HEADERS *>(base + reinterpret_cast<IMAGE_DOS_HEADER *>(base)->e_lfanew);
  uintptr_t lo = reinterpret_cast<uintptr_t>(base);
  const IMAGE_SECTION_HEADER *s = IMAGE_FIRST_SECTION(nt);
  bool in = false;
  for (int i = 0; i < nt->FileHeader.NumberOfSections && !in; i++, s++) {
    uintptr_t a = lo + s->VirtualAddress, b = a + s->Misc.VirtualSize;
    in = p >= a && p <= b && n <= b - p && (s->Characteristics & IMAGE_SCN_MEM_WRITE) &&
         !(s->Characteristics & (IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE));
  }
  if (!in) return false;
  for (uintptr_t a = p; a < p + n;) {
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(reinterpret_cast<void *>(a), &mbi, sizeof(mbi))) return false;
    if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS))) return false;
    a = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
  }
  return true;
}

void FindLightGlobals() {
  LightGlobals &g = g_lightGlobals;
  g.looked = true;
  // the junction of an index: cmp ecx, 7F; ja; mov eax, ecx; imul rcx, rax, 890; lea r8, [the array]
  uintptr_t junctions = LightSigTarget("83 F9 7F 77 24 89 C8 48 69 C8 90 08 00 00 4C 8D 05", 17);
  // the plain junctions' light function: add edi, [the clock], then the scale and the 42500 and 25000 ms cycles
  uintptr_t clock = LightSigTarget("03 3D ? ? ? ? 0F 2E 35 ? ? ? ? F3 48 0F 2A C7 F3 0F 59 C6 F3 0F 2C C0 0F 45 F8 0F 4A F8 84 DB B8 04 A6 00 00 B9 A8 61 00 00", 2);
  // the function that gives a node's light group: lea r8, [the path store] 0x4c into it; the regions are 0x1640 into the store
  uintptr_t store = LightSigTarget("41 57 41 56 41 55 41 54 56 57 55 53 48 83 EC 48 0F 29 7C 24 30 0F 29 74 24 20 44 8B 51 24 "
                                   "? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? 4C 8D 05", 79);
  uintptr_t regions = store ? store + 0x1640 : 0;
  if (!junctions) g.why = "junction array not found";
  else if (!clock) g.why = "clock not found";
  else if (!store) g.why = "path store not found";
  else if (!LightExeData(junctions, LIGHT_SLOTS * JUNCTION_SIZE)) g.why = "junction array outside the exe's data";
  else if (!LightExeData(clock, 4) || clock % 4) g.why = "clock outside the exe's data";
  else if (!LightExeData(regions, LIGHT_REGIONS * sizeof(uintptr_t)) || regions % 8) g.why = "path regions outside the exe's data";
  else {
    g.junctions = reinterpret_cast<const uint8_t *>(junctions);
    g.clock = reinterpret_cast<const uint32_t *>(clock);
    g.regions = reinterpret_cast<const uintptr_t *>(regions);
  }
  uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
  char buf[200];
  snprintf(buf, sizeof(buf), "lights: junctions exe+%llx, clock exe+%llx, path regions exe+%llx: %s", junctions ? junctions - base : 0ull,
           clock ? clock - base : 0ull, regions ? regions - base : 0ull, g.why.empty() ? "ok" : g.why.c_str());
  Log(buf);
}

// a touched guard page is put back (a stack grows through it)
int LightReadFault(EXCEPTION_POINTERS *e) {
  DWORD code = e->ExceptionRecord->ExceptionCode;
  if (code == STATUS_GUARD_PAGE_VIOLATION && e->ExceptionRecord->NumberParameters >= 2) {
    void *page = reinterpret_cast<void *>(e->ExceptionRecord->ExceptionInformation[1]);
    MEMORY_BASIC_INFORMATION mbi;
    DWORD old;
    if (VirtualQuery(page, &mbi, sizeof(mbi))) VirtualProtect(page, 1, mbi.Protect | PAGE_GUARD, &old);
  }
  return code == EXCEPTION_ACCESS_VIOLATION || code == STATUS_GUARD_PAGE_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH;
}

// n bytes of the game's heap (path regions come and go as the map streams): false where they can't be read
bool LightCopy(void *dst, uintptr_t src, size_t n) {
  if (src < 0x10000 || src >= 0x7FFFFFFF0000ull - n) return false;
  __try {
    std::memcpy(dst, reinterpret_cast<const void *>(src), n);
    return true;
  } __except (LightReadFault(GetExceptionInformation())) {
    return false;
  }
}

template <typename T>
T LightAt(const uint8_t *p, size_t off) {
  T v;
  std::memcpy(&v, p + off, sizeof(T));
  return v;
}

// a path node: +0x10 its own address (u16 region, u16 index), +0x1a s16 first link, +0x1c s16 x * 4, +0x1e s16 y * 4,
// +0x20 flags (bits 11..15 its special function: 15 is a traffic light stop), +0x24 flags (bits 11..15 its number of
// links, bit 8 a junction node); its region's links are 8 bytes each: the linked node's address, then flags
struct LightNode {
  uint32_t addr, f20, f24;
  int link0;
  float x, y;
  uintptr_t links;
};

bool ReadLightNode(uint32_t addr, LightNode &n) {
  uint32_t r = addr & 0xffff, i = addr >> 16;
  if (r >= LIGHT_REGIONS) return false;
  uint8_t region[0x30], b[PATH_NODE_SIZE];
  if (!LightCopy(region, g_lightGlobals.regions[r], sizeof(region))) return false;
  uintptr_t nodes = LightAt<uintptr_t>(region, 0x10);
  if (!nodes || i >= LightAt<uint32_t>(region, 0x18) || !LightCopy(b, nodes + size_t(i) * PATH_NODE_SIZE, sizeof(b))) return false;
  if (LightAt<uint16_t>(b, 0x10) != r) return false;
  n.addr = LightAt<uint32_t>(b, 0x10), n.link0 = LightAt<int16_t>(b, 0x1a);
  n.x = LightAt<int16_t>(b, 0x1c) * 0.25f, n.y = LightAt<int16_t>(b, 0x1e) * 0.25f;
  n.f20 = LightAt<uint32_t>(b, 0x20), n.f24 = LightAt<uint32_t>(b, 0x24), n.links = LightAt<uintptr_t>(region, 0x28);
  return true;
}

// which of a plain junction's two crossing directions an entrance node is in, as the game works it out: 1 when its road
// runs into the junction more east-west, 2 more north-south; 0 when its links can't be read
int LightGroup(const LightNode &n) {
  uint32_t count = (n.f24 >> 11) & 0x1f;
  if (!count) return 1;
  uint32_t links[32][2];
  if (n.link0 < 0 || !LightCopy(links, n.links + size_t(n.link0) * 8, count * 8)) return 0;
  for (uint32_t k = 0; k < count; k++) {
    LightNode t;
    if (links[k][1] & 0x20000 || !ReadLightNode(links[k][0], t) || !((t.f24 >> 8) & 1)) continue;
    float dx = t.x - n.x, dy = t.y - n.y;
    if (links[k][1] & 0x10000 && !(n.f24 & 4)) {  // then along the road the node came by: its first other link
      uint32_t other = links[count - 1][0];
      for (uint32_t q = 0; q < count; q++)
        if (links[q][0] != t.addr && !(links[q][1] & 0x20000)) {
          other = links[q][0];
          break;
        }
      LightNode o;
      if (ReadLightNode(other, o)) dx = n.x - o.x, dy = n.y - o.y;
    }
    return std::fabs(dx) > std::fabs(dy) ? 1 : 2;
  }
  return 1;
}

// a plain junction's light for a group at cycle time t (ms), and the ms until it changes (-1 not known)
int PlainLight(int group, uint32_t t, bool ped, int &ms) {
  int cycle = ped ? 42500 : 25000, p = static_cast<int>(t % cycle);
  ms = -1;
  if (group == 1) {
    if (p < 10000) return ms = 10000 - p, LIGHT_GREEN;
    if (p < 12500) return ms = 12500 - p, LIGHT_AMBER;
    return ms = cycle - p, LIGHT_RED;
  }
  if (group == 2) {
    if (p < 12500) return ms = 12500 - p, LIGHT_RED;
    if (p < 22500) return ms = 22500 - p, LIGHT_GREEN;
    if (p < 25000) return ms = 25000 - p, LIGHT_AMBER;
    return ms = cycle - p + 12500, LIGHT_RED;  // the pedestrian phase: red runs on through the cycle's start
  }
  return LIGHT_GREEN;
}

// A template junction's phases from now on, by the rule the game's own update uses as each phase ends: the phase after
// q is q + 1, or q + 2 where no entrance has q + 1 for its own (the skipping; not while a pedestrian crosses or waits),
// and its length is its set length with all but the amber's 2.5 s halved when nobody waits at the entrances that use
// it, doubled for 8 to 13 cars waiting there, times 2.5 for more.
struct LightPhases {
  int phases = 0, phase = 0, entrances = 0;
  bool canSkip = false, skips = false;            // the junction skips unused phases; and does so now (nobody on foot there)
  int own[LIGHT_ENTRANCES], lt[LIGHT_ENTRANCES];  // each entrance's phase and its left filter's (negative: none)
  int waiting[LIGHT_ENTRANCES];                   // cars waiting at it
  float length[LIGHT_PHASES];

  // the phase after q (how: 0 as things stand, 1 the soonest, 2 the latest), and through len its length
  int After(int q, int how, float &len) const {
    for (int from = q, guard = 0; guard <= phases; guard++) {
      q = (q + 1) % phases;
      bool used = false;
      for (int e = 0; e < entrances; e++) used = used || own[e] == q;
      if ((how == 1 ? canSkip : how == 0 && skips) && entrances > 0 && !used) q = (q + 1) % phases;
      len = length[q];
      int w = -1;
      for (int e = 0; e < entrances; e++)
        if (own[e] == q || lt[e] == q) w = std::max(w, waiting[e]);
      if (w >= 0) {
        float f = how == 1 ? 0.5f : how == 2 ? 2.5f : w == 0 ? 0.5f : w < 8 ? 1.0f : w <= 13 ? 2.0f : 2.5f;
        len = (len - LIGHT_AMBER_S) * f + LIGHT_AMBER_S;
      }
      if (len != 0 || q == from) break;  // a phase of no length is passed over
    }
    return q;
  }

  // s from the end of the present phase to the start of phase `target`; < 0 if it never comes
  float Until(int target, int how) const {
    float t = 0, len = 0;
    for (int q = phase, k = 0; k < 3 * phases; k++) {
      q = After(q, how, len);
      if (q == target) return t;
      t += std::max(len, 0.0f) + (how == 2 ? LIGHT_EXTEND_S : 0.0f);  // at the latest every phase is given the pedestrians' 3 s as well
    }
    return -1;
  }
};

// The lights of every junction the game has an object for, about ten times a second:
// "lights":{ok: 1, t (the game's clock, ms, they were worked out at), "j":[[slot (of the game's junction array), x, y, z
// (the junction's centre), template (its light template's index, -1 a plain junction), phase, left (a template's phase
// now and the s left in it), [[x, y, z, region, index (the entrance's path node: lightlog.py's a and i), colour, change,
// exact, filter, next, lo, hi, fchange, flo, fhi], ...], cars, amber], ...]}
//   cars    the vehicles registered with the junction (with none, the game frees it once it is 125 m from the player)
//   amber   s of amber before red there: 2.5, or at a plain junction with a time scale 2.5 / scale
//   colour  0 no light stop here, or not known; 1 red; 2 amber; 3 green
//   change  s until this entrance's colour next changes; null when not known
//   exact   1: change is from the junction's own timer or the clock. 0: an estimate. A template junction's red: the
//           phases before this entrance's by the game's rule (LightPhases) with the cars waiting now. Its green or amber
//           while the phase has been given its 3 s more: it then ends as soon as no pedestrian is crossing
//   filter  the colour for the leftmost lane of a road with two or more (the left turn lane), whose phase can be
//           another: colour's own where the entrance has no filter phase
//   next    the colour after this green or amber: 1 red; 3 green again (the junction's next phase is this one too: a
//           level crossing with no train); null for a red, or where not known
//   lo, hi  a template junction's red: the soonest and the latest s to its green by that rule (nobody waiting and
//           unused phases skipped; every phase stretched all the way and extended); null elsewhere. They hold while the
//           junction is not made again, which the game does not do within 125 m of the player
//   fchange, flo, fhi  the same three for the left filter, while it is red and the entrance has a filter phase of its
//           own: the likely, the soonest and the latest s to the filter's green; null elsewhere (a red filter with
//           these null has no phase of its own: it goes with the light)
// or {ok: 0, why} with nothing read: the game's code was not found (an update changed it), or its data looks wrong.
// Each good read also leaves its entrances with a light in g_lampEnts, for the lamps (LampsStep).
struct LampEntrance {
  uint32_t addr;                  // the path node, region | index << 16
  float x, y, z, tx, ty, cx, cy;  // the node; the way its traffic goes into the junction (a unit vector); the junction's centre
  int colour, filter;
  bool hasFilter;
  int plainGroup;
};
std::vector<LampEntrance> g_lampEnts;
int g_lampSeq = 0;  // counts the reads that changed g_lampEnts

std::string LightsState(double now) {
  static std::string out = "\"lights\":{\"ok\":0,\"why\":\"not read yet\"}";
  static double next = 0;
  if (now < next) return out;
  next = now + 0.1;
  const LightGlobals &g = g_lightGlobals;
  if (!g.looked) FindLightGlobals();
  auto fail = [&](const std::string &why) {
    if (!g_lampEnts.empty()) g_lampEnts.clear(), g_lampSeq++;
    return out = "\"lights\":{\"ok\":0,\"why\":\"" + why + "\"}";
  };
  if (!g.why.empty()) return fail(g.why);
  uint32_t clock = *g.clock;
  std::string list;
  std::vector<LampEntrance> ents;
  char buf[240];
  for (int slot = 0; slot < LIGHT_SLOTS; slot++) {
    const uint8_t *j = g.junctions + slot * JUNCTION_SIZE;
    if (LightAt<int32_t>(j, 0x7d4) <= 0) continue;  // its number of junction nodes: none in a free slot
    int entrances = LightAt<int32_t>(j, 0x7f8), phases = LightAt<int32_t>(j, 0x800), phase = LightAt<int32_t>(j, 0x804);
    int tmpl = LightAt<int32_t>(j, 0x81c), offset = LightAt<int32_t>(j, 0x80c);
    float left = LightAt<float>(j, 0x808), scale = LightAt<float>(j, 0x810);
    float cx = LightAt<float>(j, 0x7a0), cy = LightAt<float>(j, 0x7a4), cz = LightAt<float>(j, 0x7a8);
    if (LightAt<int32_t>(j, 0x7d4) > 8 || entrances < 0 || entrances > LIGHT_ENTRANCES)
      return fail("junction " + std::to_string(slot) + ": " + std::to_string(LightAt<int32_t>(j, 0x7d4)) + " nodes, " + std::to_string(entrances) + " entrances");
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) || std::fabs(cx) > 20000 || std::fabs(cy) > 20000 || std::fabs(cz) > 5000)
      return fail("junction " + std::to_string(slot) + ": centre out of range");
    if (tmpl >= 0 && (phases < 0 || phases > LIGHT_PHASES || !std::isfinite(left)))
      return fail("junction " + std::to_string(slot) + ": " + std::to_string(phases) + " phases");
    if (tmpl < 0 && (!std::isfinite(scale) || std::fabs(scale) > 1000)) return fail("junction " + std::to_string(slot) + ": time scale out of range");
    bool allRed = j[0x884] && (j[0x886] || !j[0x887]), ped = j[0x888] != 0, extended = j[0x889] != 0;
    int cars = 0;
    for (int k = 0; k < 128; k++) cars += LightAt<uintptr_t>(j, 0x300 + 8 * k) != 0;
    LightPhases ph;
    ph.phases = tmpl >= 0 ? phases : 0, ph.phase = phase, ph.entrances = entrances;
    ph.canSkip = j[0x885] != 0, ph.skips = ph.canSkip && !LightAt<int32_t>(j, 0x830) && !LightAt<int32_t>(j, 0x834);  // nobody crossing on foot, or waiting to
    for (int e = 0; e < entrances; e++) {
      uint32_t flags = LightAt<uint32_t>(j + e * ENTRANCE_SIZE, 0x20);
      // the phase numbers are signed nibbles, as the game reads them: 8 to 15 match no phase
      ph.own[e] = static_cast<int>((flags >> 8) & 0xf), ph.lt[e] = static_cast<int>((flags >> 12) & 0xf), ph.waiting[e] = flags & 0xff;
      if (ph.own[e] > 7) ph.own[e] -= 16;
      if (ph.lt[e] > 7) ph.lt[e] -= 16;
    }
    for (int p = 0; p < ph.phases; p++) {
      ph.length[p] = LightAt<float>(j, 0x700 + 4 * p);
      if (!std::isfinite(ph.length[p]) || ph.length[p] < 0 || ph.length[p] > 1000) ph.phases = 0;
    }
    if (phase < 0 || phase >= ph.phases) ph.phases = 0;  // nothing to walk: the colours are given, the times to green are not
    // a plain junction's time in its cycle, in the game's own arithmetic
    uint32_t t = static_cast<uint32_t>(offset) + clock;
    if (scale != 1.0f) t = static_cast<uint32_t>(static_cast<int64_t>(static_cast<float>(t) * scale));
    snprintf(buf, sizeof(buf), "%s[%d,%.1f,%.1f,%.1f,%d,%d,%.2f,[", list.empty() ? "" : ",", slot, cx, cy, cz, tmpl, tmpl >= 0 ? phase : 0,
             tmpl >= 0 ? left : 0.0f);
    list += buf;
    for (int e = 0; e < entrances; e++) {
      const uint8_t *en = j + e * ENTRANCE_SIZE;
      uint32_t addr = LightAt<uint32_t>(en, 0x18);
      int a = ph.own[e], lt = ph.lt[e];  // the phases it is green in: its own, its left filter's (-1 none)
      int colour = LIGHT_NONE, filter = LIGHT_NONE, exact = 0, after = LIGHT_NONE;
      float change = -1, lo = -1, hi = -1, fchange = -1, flo = -1, fhi = -1;  // s; < 0 not known
      // only a node whose special function is 15 is a light stop: the game's drivers stop at no other, and a template
      // junction's other entrances have no phase set (their bits change at random)
      LightNode n;
      bool stop = ReadLightNode(addr, n) && ((n.f20 >> 11) & 0x1f) == 15;
      int plainGroup = stop && tmpl < 0 ? LightGroup(n) : 0;
      if (stop && allRed) {
        colour = filter = LIGHT_RED;
      } else if (stop && tmpl >= 0) {
        auto in = [&](int ph) { return ph == phase ? (left < LIGHT_AMBER_S ? LIGHT_AMBER : LIGHT_GREEN) : LIGHT_RED; };
        colour = in(a), filter = in(lt == -1 ? a : lt);
        if (colour != LIGHT_RED) {
          change = colour == LIGHT_GREEN ? left - LIGHT_AMBER_S : left, exact = !extended;
          float len;
          if (ph.phases > 0) after = ph.After(phase, 0, len) == a ? LIGHT_GREEN : LIGHT_RED;
        } else if (a >= 0 && a < ph.phases) {  // the phases between now and its own
          float now0 = std::max(left, 0.0f), est = ph.Until(a, 0), soon = ph.Until(a, 1), late = ph.Until(a, 2);
          if (est >= 0) change = now0 + est;
          if (soon >= 0) lo = (extended ? 0.0f : now0) + soon;
          if (late >= 0) hi = now0 + (extended ? 0.0f : LIGHT_EXTEND_S) + late;
        }
        if (filter == LIGHT_RED && lt >= 0 && lt != a && lt < ph.phases) {  // the left filter's own phase, likewise
          float now0 = std::max(left, 0.0f), est = ph.Until(lt, 0), soon = ph.Until(lt, 1), late = ph.Until(lt, 2);
          if (est >= 0) fchange = now0 + est;
          if (soon >= 0) flo = (extended ? 0.0f : now0) + soon;
          if (late >= 0) fhi = now0 + (extended ? 0.0f : LIGHT_EXTEND_S) + late;
        }
      } else if (stop) {
        int ms = -1;
        if (plainGroup) {
          colour = filter = PlainLight(plainGroup, t, ped, ms);
          if (ms >= 0) change = ms / 1000.0f / (scale != 0 ? scale : 1.0f), exact = 1;
          if (colour != LIGHT_RED) after = LIGHT_RED;
        }
      }
      float x = LightAt<float>(en, 0), y = LightAt<float>(en, 4), z = LightAt<float>(en, 8);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(change))
        return fail("junction " + std::to_string(slot) + " entrance " + std::to_string(e) + ": not a number");
      if (colour != LIGHT_NONE) {
        // the entrance's direction points out of the junction, towards the traffic coming in; where it is no unit
        // vector, or does not lie the junction's way, the way to the junction's centre stands in for it
        float tx = -LightAt<float>(en, 0x10), ty = -LightAt<float>(en, 0x14), len = std::hypot(tx, ty);
        float ox = cx - x, oy = cy - y, olen = std::hypot(ox, oy);
        if (!(len > 0.8f && len < 1.2f) || (olen > 1.0f && tx * ox + ty * oy <= 0)) tx = ox, ty = oy, len = olen;
        if (len > 0.01f) ents.push_back({addr, x, y, z, tx / len, ty / len, cx, cy, colour, filter, tmpl >= 0 && lt >= 0 && lt != a, plainGroup});
      }
      char ch[24] = "null";
      if (change > -0.5f) snprintf(ch, sizeof(ch), "%.2f", std::max(change, 0.0f));  // a timer just run out is a little under 0
      char nx[8] = "null", cl[24] = "null", chi[24] = "null", fc[24] = "null", fl[24] = "null", fh[24] = "null";
      if (after) snprintf(nx, sizeof(nx), "%d", after);
      if (lo >= 0) snprintf(cl, sizeof(cl), "%.2f", lo);
      if (hi >= 0) snprintf(chi, sizeof(chi), "%.2f", hi);
      if (fchange >= 0) snprintf(fc, sizeof(fc), "%.2f", fchange);
      if (flo >= 0) snprintf(fl, sizeof(fl), "%.2f", flo);
      if (fhi >= 0) snprintf(fh, sizeof(fh), "%.2f", fhi);
      snprintf(buf, sizeof(buf), "%s[%.1f,%.1f,%.1f,%u,%u,%d,%s,%d,%d,%s,%s,%s,%s,%s,%s,%d]", e ? "," : "", x, y, z, addr & 0xffff, addr >> 16, colour, ch,
               exact, filter, nx, cl, chi, fc, fl, fh, tmpl >= 0 && lt >= 0 && lt != a);
      list += buf;
    }
    snprintf(buf, sizeof(buf), "],%d,%.2f]", cars, LIGHT_AMBER_S / (tmpl < 0 && scale > 0.01f ? scale : 1.0f));
    list += buf;
  }
  g_lampEnts.swap(ents), g_lampSeq++;
  return out = "\"lights\":{\"ok\":1,\"t\":" + std::to_string(clock) + ",\"j\":[" + list + "]}";
}

// The lights command's rec=path secs=s: each new lights block with the witness block of the same tick, a line each
// {wall (s, the system's clock), lights, witness}, added to the file for that long: to check the lights against a
// reading of the game's memory from outside, and against the cars.
struct LightsRec {
  std::string path, last;
  double until = 0;
} g_lightsRec;

void RecordLights(double now, const std::string &lights, const std::string &witness) {
  LightsRec &r = g_lightsRec;
  if (now >= r.until || lights == r.last) return;
  r.last = lights;
  FILE *f = nullptr;
  if (fopen_s(&f, r.path.c_str(), "ab") || !f) return;
  FILETIME ft;
  GetSystemTimePreciseAsFileTime(&ft);
  double wall = ((static_cast<uint64_t>(ft.dwHighDateTime) << 32 | ft.dwLowDateTime) - 116444736000000000ull) / 1e7;
  fprintf(f, "{\"wall\":%.3f,%s,%s}\n", wall, lights.c_str(), witness.c_str());
  fclose(f);
}

// Traffic light lamps matched to the approaches their signal heads face. The game can draw a lamp in a crossing road's
// colour (at J94, the lamp facing 429:403 shows 429:395). Report matches even with lamp_fix off so they can be checked
// before enabling SET_ENTITY_TRAFFICLIGHT_OVERRIDE. An ambiguous or missing match keeps the game's colour.
// State: "lamps":{on, l: [[x, y, model, region, index, colour, set, pinned, other], ...]}. x and y mark the pole,
// region and index identify the matched entrance (-1, -1 none), colour is the entrance's colour from the lights block,
// and set is the override given (0 green, 1 red, 2 amber, -1 none). other marks a nearer junction centre.
// An optional final list on an ambiguous pole gives the competing [region, index] pairs.
// read: [pole x, y, z, matched region, index, expected colour, stable mismatch, [[head x, y, z, colour, bound region, index], ...]].
constexpr float LAMP_NEAR = 120.0f, LAMP_COS = 0.94f, LAMP_BEHIND = 6.0f, LAMP_AHEAD = 55.0f, LAMP_ACROSS = 22.0f, LAMP_UP = 8.0f, LAMP_CENTRE = 45.0f;
constexpr float LAMP_QUEUE_M = 8.0f, LAMP_NEAR_VIEW_M = 10.0f, LAMP_VIEW_COS = 0.7071f;
constexpr float LAMP_TURN_M = 100.0f, LAMP_MARGIN_M = 4.0f;  // penalise direction mismatch and require a clear best approach
constexpr double LAMP_FIND = 1.0;  // s between walks of the object pool for lamps
struct LampModel {
  const char *name;
  float headX;
};
// The stock signal lenses face local -Y. Match at the middle of the vehicle signal heads, which may be several metres
// along the arm from the pole (from the traffic_light bones in the stock v_traffic_lights models).
constexpr LampModel LAMP_MODELS[] = {
    {"prop_traffic_01a", -2.29f}, {"prop_traffic_01b", -4.69f}, {"prop_traffic_01d", -6.11f}, {"prop_traffic_03a", -0.35f},
};

struct LampPin {
  float x, y;         // the lamp, within 2 m
  int model, region, index;  // its model and node; region -1: left to the game
};
const LampPin LAMP_PINS[] = {
    {-1063.1f, -1304.3f, 1, 429, 403},  // eastbound into junction 94; the game shows the crossing road's 429:395
};

struct LampHead {
  P3 pos;
  uint32_t source, target;  // the renderer's binding and the entrance this head serves
  float cx, cy;             // the target's junction centre
  int colour, expected;
  bool filter, mismatch;
  std::vector<uint32_t> sharedApproach;
};

struct LampHeadCheck {
  uint64_t key = 0;
  double since = 0;
};

constexpr int LAMP_HEAD_SLOTS = 7;  // slot 4 is the pedestrian signal

struct Lamp {
  Entity e = 0;
  int model = 0;                    // index in LAMP_MODELS
  float x = 0, y = 0, z = 0;
  float headX = 0, headY = 0;       // world position of the signal heads in plan view
  float dx = 0, dy = 0;             // away from the drivers who see the lenses
  int pin = -1;                     // index in LAMP_PINS
  int set = -1;                     // the override given: 0 green, 1 red, 2 amber; -1 none
  uint32_t addr = 0;                // the entrance shown, 0 none
  int colour = LIGHT_NONE;
  bool other = false, found = false;
  std::vector<LampHead> heads;
  std::array<LampHeadCheck, LAMP_HEAD_SLOTS> headChecks{};
};

struct Lamps {
  bool on = false;  // the ini's lamp_fix, or the lamps command
  double nextFind = 0;
  int seq = -1;
  std::vector<Lamp> list;
  std::vector<std::vector<P3>> candidateMarks;
  std::string state = "\"lamps\":{\"on\":0,\"l\":[]}";
} g_lamps;

void LampOverride(Lamp &l, int set) {
  if (set != l.set && DOES_ENTITY_EXIST(l.e)) SET_ENTITY_TRAFFICLIGHT_OVERRIDE(l.e, set < 0 ? 3 : set);  // 3 the game's own
  l.set = set;
}

// every lamp back to the game's own colour, and forgotten
void LampsReset() {
  for (Lamp &l : g_lamps.list) LampOverride(l, -1);
  g_lamps.list.clear();
  g_lamps.candidateMarks.clear();
  g_lamps.seq = -1;
}

void FindLamps(const Vector3 &me) {
  static Hash hashes[std::size(LAMP_MODELS)] = {};
  if (!hashes[0])
    for (size_t i = 0; i < std::size(LAMP_MODELS); i++) hashes[i] = GET_HASH_KEY(LAMP_MODELS[i].name);
  static ObjectHandles handles;
  int n = AllObjects(handles);
  std::vector<Lamp> &list = g_lamps.list;
  for (Lamp &l : list) l.found = false;
  for (int i = 0; i < n; i++) {
    Hash h = GET_ENTITY_MODEL(handles[i]);
    int model = -1;
    for (size_t k = 0; k < std::size(hashes) && model < 0; k++)
      if (h == hashes[k]) model = static_cast<int>(k);
    if (model < 0) continue;
    Vector3 p = GET_ENTITY_COORDS(handles[i], FALSE);
    if (std::hypot(p.x - me.x, p.y - me.y) > LAMP_NEAR) continue;
    auto it = std::find_if(list.begin(), list.end(), [&](const Lamp &l) { return l.e == handles[i]; });
    if (it != list.end() && it->model == model && std::hypot(it->x - p.x, it->y - p.y) < 0.5f) {
      it->found = true;
      continue;
    }
    if (it != list.end()) list.erase(it);  // a handle given to another object
    Lamp l;
    l.e = handles[i], l.model = model, l.x = p.x, l.y = p.y, l.z = p.z, l.found = true;
    const float headX = LAMP_MODELS[model].headX;
    Vector3 head = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(l.e, headX, 0.0f, 0.0f);
    Vector3 ahead = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(l.e, headX, 1.0f, 0.0f);
    l.headX = head.x, l.headY = head.y;
    float dx = ahead.x - head.x, dy = ahead.y - head.y, len = std::hypot(dx, dy);
    if (len > 0.01f) l.dx = dx / len, l.dy = dy / len;
    for (size_t k = 0; k < std::size(LAMP_PINS) && l.pin < 0; k++)
      if (model == LAMP_PINS[k].model && std::hypot(LAMP_PINS[k].x - p.x, LAMP_PINS[k].y - p.y) < 2.0f) l.pin = static_cast<int>(k);
    list.push_back(l);
  }
  for (Lamp &l : list)
    if (!l.found) LampOverride(l, -1);
  std::erase_if(list, [](const Lamp &l) { return !l.found; });
}

// The stock renderer looks up a traffic extension on the prop and another on its model. Guard the exact
// lookup call sites and colour-mask read before using the 15 Sep Enhanced layout.
bool LampRenderLayout(uintptr_t exe) {
  constexpr uint8_t lookups[] = {
      0x48, 0x8d, 0x4d, 0x08, 0x8b, 0x15, 0xe5, 0x52, 0x35, 0x03, 0xe8, 0x1c, 0x2c, 0xc2, 0xff,
      0x48, 0x85, 0xc0, 0x0f, 0x84, 0x93, 0x06, 0x00, 0x00, 0x49, 0x89, 0xc6, 0x49, 0x8d, 0x4d, 0x10,
      0x8b, 0x15, 0x12, 0x13, 0x36, 0x03, 0xe8, 0x01, 0x2c, 0xc2, 0xff,
  };
  constexpr uint8_t mask[] = {0x42, 0x0f, 0xb6, 0x4c, 0x21, 0x31, 0x41, 0x0f, 0x44, 0xd1, 0x85, 0xca};
  uint8_t a[sizeof(lookups)], b[sizeof(mask)];
  return LightCopy(a, exe + 0x13ca3b5, sizeof(a)) && !std::memcmp(a, lookups, sizeof(a)) &&
         LightCopy(b, exe + 0x13ca9e9, sizeof(b)) && !std::memcmp(b, mask, sizeof(b)) &&
         LightExeData(exe + 0x471f6a4, 4) && LightExeData(exe + 0x472b6ec, 4);
}

using LampLookup = uintptr_t (*)(uintptr_t, uint32_t);

uintptr_t GuardedLampLookup(LampLookup lookup, uintptr_t container, uint32_t type) {
  __try {
    return lookup(container, type);
  } __except (LightReadFault(GetExceptionInformation())) {
    return 0;
  }
}

bool ReadLampExtensions(Entity entity, uint8_t (&prop)[0x38], uint8_t (&model)[0x10]) {
  using BaseFn = uint8_t *(*)(int);
  static const auto exe = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
  static const bool layout = LampRenderLayout(exe);
  static const auto base = reinterpret_cast<BaseFn>(
      GetProcAddress(GetModuleHandleW(L"ScriptHookV.dll"), "?getScriptHandleBaseAddress@@YAPEAEH@Z"));
  if (!layout || !base) return false;
  const auto lookup = reinterpret_cast<LampLookup>(exe + 0xfecfe0);
  const auto addr = reinterpret_cast<uintptr_t>(base(entity));
  uint32_t flags, propType, modelType;
  uintptr_t modelInfo = 0;
  if (!addr || !LightCopy(&flags, addr + 0xc0, sizeof(flags)) || (flags & 1) || ((flags >> 23) & 3) != 3 ||
      !LightCopy(&modelInfo, addr + 0x20, sizeof(modelInfo)) || !modelInfo ||
      !LightCopy(&propType, exe + 0x472b6ec, sizeof(propType)) ||
      !LightCopy(&modelType, exe + 0x471f6a4, sizeof(modelType))) return false;
  const uintptr_t propExt = GuardedLampLookup(lookup, addr + 0x10, propType);
  const uintptr_t modelExt = GuardedLampLookup(lookup, modelInfo + 8, modelType);
  return LightCopy(prop, propExt, sizeof(prop)) && LightCopy(model, modelExt, sizeof(model));
}

// The same renderer has one phase for a ball and may use a second for a filter. The per-head
// selector opts out of the filter. A missing filter phase falls back to the ball.
int TemplateHeadColour(const uint8_t *j, const uint8_t *entrance, bool useBall, bool &filter) {
  const uint32_t flags = LightAt<uint32_t>(entrance, 0x20);
  const int ballPhase = int((flags >> 8) & 15), filterPhase = int((flags >> 12) & 15);
  const int phases = LightAt<int32_t>(j, 0x800), active = LightAt<int32_t>(j, 0x804);
  const float left = LightAt<float>(j, 0x808);
  filter = !useBall && filterPhase != 15 && filterPhase != ballPhase;
  const int phase = filter ? filterPhase : ballPhase;
  if (active < 0 || active >= phases || phase >= 8 || phase >= phases || !std::isfinite(left)) return LIGHT_NONE;
  const bool allRed = j[0x884] && (j[0x886] || !j[0x887]);
  return allRed || active != phase ? LIGHT_RED : left < LIGHT_AMBER_S ? LIGHT_AMBER : LIGHT_GREEN;
}

bool SamePlainApproach(const LampEntrance &a, const LampEntrance &b) {
  return a.plainGroup > 0 && a.plainGroup == b.plainGroup &&
         std::hypot(a.cx - b.cx, a.cy - b.cy) < 0.2f && std::fabs(a.z - b.z) < 1.5f &&
         std::hypot(a.x - b.x, a.y - b.y) <= 8.0f && a.tx * b.tx + a.ty * b.ty >= LAMP_COS;
}

void ReadLampHeads(Lamp &l, const LampEntrance &faced, double now) {
  std::array<LampHeadCheck, LAMP_HEAD_SLOTS> checks{};
  checks.swap(l.headChecks);
  const auto &g = g_lightGlobals;
  if (!g.junctions || !g.clock) return;
  uint8_t prop[0x38], model[0x10];
  if (!ReadLampExtensions(l.e, prop, model) || !prop[0x2a] || prop[0x28] >= LIGHT_SLOTS || model[0xf] > 8) return;
  const uint8_t *j = g.junctions + prop[0x28] * JUNCTION_SIZE;
  const int entrances = LightAt<int32_t>(j, 0x7f8), tmpl = LightAt<int32_t>(j, 0x81c);
  if (LightAt<int32_t>(j, 0x7d4) <= 0 || entrances < 1 || entrances > LIGHT_ENTRANCES || tmpl < -1) return;
  const float cx = LightAt<float>(j, 0x7a0), cy = LightAt<float>(j, 0x7a4);
  uint32_t t = 0;
  if (tmpl == -1) {
    const float scale = LightAt<float>(j, 0x810);
    if (!std::isfinite(scale) || scale <= 0 || scale > 1000) return;
    t = static_cast<uint32_t>(LightAt<int32_t>(j, 0x80c)) + *g.clock;
    if (scale != 1.0f) t = static_cast<uint32_t>(static_cast<int64_t>(static_cast<float>(t) * scale));
  }

  for (int head = 0; head < std::min<int>(model[0xf], LAMP_HEAD_SLOTS); head++) {
    const int entrance = prop[0x18 + 2 * head], bone = model[8 + head];
    if (head == 4 || entrance >= entrances || bone == 0xff) continue;
    const uint8_t *en = j + entrance * ENTRANCE_SIZE;
    const uint32_t source = LightAt<uint32_t>(en, 0x18);
    bool filter = false;
    int colour = LIGHT_NONE;
    if (tmpl >= 0) {
      colour = TemplateHeadColour(j, en, prop[0x19 + 2 * head] != 0, filter);
    } else {
      LightNode n;
      if (!ReadLightNode(source, n)) continue;
      const uint32_t special = (n.f20 >> 11) & 0x1f;
      if (special != 15 && special != 16) continue;
      const int group = LightGroup(n);
      if (!group) continue;
      int ms;
      colour = special == 16 ? LIGHT_AMBER : PlainLight(group, t, j[0x888] != 0, ms);
    }
    if (colour == LIGHT_NONE) continue;
    const int mask = colour == LIGHT_RED ? 4 : colour == LIGHT_AMBER ? 2 : 1;
    if (prop[0x31 + head] & mask) continue;

    Vector3 pos = GET_WORLD_POSITION_OF_ENTITY_BONE(l.e, bone);
    const uintptr_t matrices = LightAt<uintptr_t>(prop, 8);
    if (prop[0x30] && matrices) {
      float translation[3];
      if (LightCopy(translation, matrices + 0x40 * head + 0x30, sizeof(translation)))
        pos.x = translation[0], pos.y = translation[1], pos.z = translation[2];
    }
    const float dz = pos.z - l.z;
    if (!(dz > 1.0f && dz < 10.0f && std::hypot(pos.x - l.x, pos.y - l.y) < 14.0f)) continue;

    // A mast can serve a separate turn entrance alongside the main approach. Use that entrance only
    // within the same junction and direction, so a wrong binding across the junction still disagrees.
    const LampEntrance *target = &faced;
    if (tmpl < 0 && std::hypot(cx - faced.cx, cy - faced.cy) < 0.2f) {
      for (const LampEntrance &entry : g_lampEnts)
        if (entry.addr == source && SamePlainApproach(faced, entry)) {
          target = &entry;
          break;
        }
    } else if (tmpl >= 0 && std::hypot(cx - faced.cx, cy - faced.cy) < 0.2f) {
      for (const LampEntrance &turn : g_lampEnts)
        if (turn.addr == source && std::hypot(turn.cx - faced.cx, turn.cy - faced.cy) < 0.2f &&
            std::hypot(turn.x - faced.x, turn.y - faced.y) < 20.0f && turn.tx * faced.tx + turn.ty * faced.ty >= LAMP_COS) {
          target = &turn;
          break;
        }
    }
    const int expected = filter ? (target->hasFilter ? target->filter : LIGHT_NONE) : target->colour;
    const uint64_t key = expected && expected != colour ? (static_cast<uint64_t>(target->addr) << 8) | (expected << 4) | colour : 0;
    l.headChecks[head] = {key, key && key == checks[head].key ? checks[head].since : now};
    const bool mismatch = key && now - l.headChecks[head].since >= 0.7;
    LampHead &headRead = l.heads.emplace_back(LampHead{{pos.x, pos.y, pos.z}, source, target->addr,
                                                       target->cx, target->cy, colour, expected, filter, mismatch, {}});
    if (!filter && target->plainGroup && source == target->addr) {
      for (const LampEntrance &entry : g_lampEnts)
        if (entry.addr != target->addr && SamePlainApproach(*target, entry)) headRead.sharedApproach.push_back(entry.addr);
    }
  }
}

struct LampCandidate {
  const LampEntrance *entrance;
  float score;
};

// Return the matched entrance, or the close candidates if there is no clear winner.
const LampEntrance *LampFaces(const Lamp &l, bool &other, std::vector<LampCandidate> &candidates) {
  candidates.clear();
  const LampEntrance *best = nullptr;
  float bestD = INFINITY, nextD = INFINITY, bestC = INFINITY;
  const LampPin *pin = l.pin >= 0 ? &LAMP_PINS[l.pin] : nullptr;
  other = false;
  if (pin && pin->region < 0) return nullptr;
  for (const LampEntrance &e : g_lampEnts) {
    if ((e.cx - e.x) * e.tx + (e.cy - e.y) * e.ty <= 0) continue;
    if (std::fabs(l.z - e.z) > LAMP_UP) continue;
    const float c = std::hypot(l.x - e.cx, l.y - e.cy);
    if (pin) {
      if (e.addr == (static_cast<uint32_t>(pin->region) | static_cast<uint32_t>(pin->index) << 16) && c < bestC) {
        best = &e, bestC = c;
      }
      continue;
    }
    const float px = l.headX - e.x, py = l.headY - e.y;
    const float ahead = px * e.tx + py * e.ty, across = std::fabs(-px * e.ty + py * e.tx);
    const float facing = l.dx * e.tx + l.dy * e.ty;
    if (facing < LAMP_COS || ahead < -LAMP_BEHIND || ahead > LAMP_AHEAD || across > LAMP_ACROSS || c > LAMP_CENTRE) continue;
    // A node can be an exit from one junction and an entrance into the next. A near-side
    // candidate on that shared node does not claim a pole closer to the opposite junction.
    if (ahead < 0 && std::any_of(g_lampEnts.begin(), g_lampEnts.end(), [&](const LampEntrance &shared) {
          return shared.addr == e.addr && shared.tx * e.tx + shared.ty * e.ty < 0 &&
                 std::hypot(l.x - shared.cx, l.y - shared.cy) < c - 2.0f;
        })) continue;
    // A parallel approach can still be beside or behind the lamp's face. For a near-side signal,
    // check from farther back in the same lane so the driver can see it before reaching the pole.
    const float eye = std::max(LAMP_QUEUE_M, LAMP_NEAR_VIEW_M - ahead);
    const float vx = px + eye * e.tx, vy = py + eye * e.ty;
    if (vx * l.dx + vy * l.dy < LAMP_VIEW_COS * std::hypot(vx, vy)) continue;

    // At wide junctions, distance alone gives parallel stop lines nearly the same score.
    const float d = std::hypot(px, py) + across + LAMP_TURN_M * (1.0f - facing);
    auto candidate = std::find_if(candidates.begin(), candidates.end(), [&](const LampCandidate &c) { return c.entrance->addr == e.addr; });
    if (candidate == candidates.end()) candidates.push_back({&e, d});
    else if (d < candidate->score) *candidate = {&e, d};
    if (!best || d < bestD) {
      if (best && e.addr != best->addr) nextD = bestD;
      best = &e, bestD = d, bestC = c;
    } else if (e.addr != best->addr) {
      nextD = std::min(d, nextD);
    }
  }
  if (best && !pin && nextD - bestD < LAMP_MARGIN_M) {
    std::erase_if(candidates, [bestD](const LampCandidate &c) { return c.score - bestD >= LAMP_MARGIN_M; });
    for (const LampCandidate &candidate : candidates)
      if (candidate.entrance != best && !SamePlainApproach(*best, *candidate.entrance)) return nullptr;
  }
  candidates.clear();
  if (!best) return nullptr;
  for (const LampEntrance &e : g_lampEnts)
    other = other || (std::fabs(l.z - e.z) <= LAMP_UP && std::hypot(l.x - e.cx, l.y - e.cy) < bestC - 2.0f);
  return best;
}

void LampsStep(double now) {
  Lamps &L = g_lamps;
  if (now >= L.nextFind) {
    L.nextFind = now + LAMP_FIND;
    FindLamps(GET_ENTITY_COORDS(PLAYER_PED_ID(), TRUE));
    L.seq = -1;  // the set of nearby lamps can change without a new lights read
  }
  if (L.seq == g_lampSeq) return;  // only on a new lights read (ten times a second)
  L.seq = g_lampSeq;
  std::string list, reads;
  char buf[160];
  L.candidateMarks.clear();
  std::vector<LampCandidate> candidates;
  for (Lamp &l : L.list) {
    bool other = false;
    const LampEntrance *e = LampFaces(l, other, candidates);
    uint32_t addr = e ? e->addr : 0;
    if (addr != l.addr || other != l.other) {
      if (e && (l.pin >= 0 || other))
        Log(std::string("lamp ") + LAMP_MODELS[l.model].name + " at " + Num(l.x) + "," + Num(l.y) + " shows " + std::to_string(addr & 0xffff) + ":" +
            std::to_string(addr >> 16) + (l.pin >= 0 ? " (pinned)" : "") + (other ? ", another junction's centre nearer" : ""));
      l.addr = addr, l.other = other;
    }
    l.colour = e ? e->colour : LIGHT_NONE;
    if (L.on) LampOverride(l, l.colour == LIGHT_RED ? 1 : l.colour == LIGHT_AMBER ? 2 : l.colour == LIGHT_GREEN ? 0 : -1);
    snprintf(buf, sizeof(buf), "%s[%.1f,%.1f,\"%s\",%d,%d,%d,%d,%d,%d", list.empty() ? "" : ",", l.x, l.y, LAMP_MODELS[l.model].name + 13,  // (past "prop_traffic_")
             e ? static_cast<int>(addr & 0xffff) : -1, e ? static_cast<int>(addr >> 16) : -1, l.colour, l.set, l.pin >= 0, l.other);
    list += buf;
    if (!candidates.empty()) {
      constexpr float r = 1.2f;
      const P3 pole{l.x, l.y, l.z};
      L.candidateMarks.push_back({{l.x + r, l.y, l.z}, {l.x, l.y + r, l.z}, {l.x - r, l.y, l.z}, {l.x, l.y - r, l.z}, {l.x + r, l.y, l.z}});
      list += ",[";
      bool first = true;
      for (const LampCandidate &c : candidates) {
        const LampEntrance &en = *c.entrance;
        L.candidateMarks.push_back({pole, {en.x, en.y, en.z}});
        snprintf(buf, sizeof(buf), "%s[%u,%u]", first ? "" : ",", en.addr & 0xffff, en.addr >> 16);
        list += buf;
        first = false;
      }
      list += "]";
    }
    list += "]";
    l.heads.clear();
    if (e && !L.on) ReadLampHeads(l, *e, now);
    else l.headChecks = {};
    if (!l.heads.empty()) {
      const bool mismatch = std::any_of(l.heads.begin(), l.heads.end(), [](const LampHead &h) { return h.mismatch; });
      snprintf(buf, sizeof(buf), "%s[%.2f,%.2f,%.2f,%u,%u,%d,%d,[", reads.empty() ? "" : ",",
               l.x, l.y, l.z, addr & 0xffff, addr >> 16, l.colour, mismatch);
      reads += buf;
      bool first = true;
      for (const LampHead &h : l.heads) {
        snprintf(buf, sizeof(buf), "%s[%.2f,%.2f,%.2f,%d,%u,%u,%u,%u,%d,%d,%d,%.2f,%.2f", first ? "" : ",",
                 h.pos.x, h.pos.y, h.pos.z, h.colour, h.source & 0xffff, h.source >> 16,
                 h.target & 0xffff, h.target >> 16, h.expected, h.filter, h.mismatch, h.cx, h.cy);
        reads += buf;
        if (!h.sharedApproach.empty()) {
          reads += ",[";
          const char *sep = "";
          for (uint32_t addr : h.sharedApproach) {
            snprintf(buf, sizeof(buf), "%s[%u,%u]", sep, addr & 0xffff, addr >> 16);
            reads += buf;
            sep = ",";
          }
          reads += "]";
        }
        reads += "]";
        first = false;
      }
      snprintf(buf, sizeof(buf), "],[%.4f,%.4f]]", l.dx, l.dy);
      reads += buf;
    }
  }
  L.state = "\"lamps\":{\"on\":" + std::to_string(L.on) + ",\"l\":[" + list + "],\"read\":[" + reads + "]}";
}

std::string LampsState() { return g_lamps.state; }

int DrawLampCandidates(const DebugView &view, float lift, int budget) {
  constexpr KindStyle style{'?', 255, 45, 230, 245, 0.22f, 1.0f, 0.6f, 0.35f};
  int used = 0;
  for (const auto &mark : g_lamps.candidateMarks) {
    if (used >= budget) break;
    used += DrawStrip(mark, style, style.width, style.lift + lift, view, budget - used);
  }
  return used;
}

// The inner box shows the read colour. White marks the head the driver uses, and cyan marks disagreement.
void DrawLampHeads(const DebugView &view, double now) {
  constexpr float r = 0.42f, front = 0.24f;
  const bool active = g_plan.selectedLight && now - g_plan.t < PLAN_STALE;
  for (const Lamp &l : g_lamps.list) {
    if (std::hypot(l.x - view.x, l.y - view.y) > view.dist) continue;
    for (const LampHead &h : l.heads) {
      const int red = h.colour == LIGHT_GREEN ? 35 : 255;
      const int green = h.colour == LIGHT_RED ? 35 : h.colour == LIGHT_AMBER ? 165 : 235;
      const float x = h.pos.x - l.dx * front, y = h.pos.y - l.dy * front, z = h.pos.z;
      auto box = [&](float size, int br, int bg, int bb) {
        const float dx = -l.dy * size, dy = l.dx * size;
        DRAW_LINE(x - dx, y - dy, z - size, x + dx, y + dy, z - size, br, bg, bb, 255);
        DRAW_LINE(x - dx, y - dy, z + size, x + dx, y + dy, z + size, br, bg, bb, 255);
        DRAW_LINE(x - dx, y - dy, z - size, x - dx, y - dy, z + size, br, bg, bb, 255);
        DRAW_LINE(x + dx, y + dy, z - size, x + dx, y + dy, z + size, br, bg, bb, 255);
      };
      box(r, red, green, 45);
      if (active && h.expected != LIGHT_NONE && h.filter == g_plan.lightFilter &&
          std::hypot(h.cx - g_plan.lightX, h.cy - g_plan.lightY) < 0.2f &&
          (h.target == g_plan.selectedLight ||
           std::find(h.sharedApproach.begin(), h.sharedApproach.end(), g_plan.selectedLight) != h.sharedApproach.end()))
        box(r + 0.18f, 255, 255, 255);
      if (h.mismatch) {
        const float dx = -l.dy * r, dy = l.dx * r;
        DRAW_LINE(x - dx, y - dy, z - r, x + dx, y + dy, z + r, 40, 230, 255, 255);
        DRAW_LINE(x - dx, y - dy, z + r, x + dx, y + dy, z - r, 40, 230, 255, 255);
      }
    }
  }
}

std::string WeatherName(Hash h) {
  static const char *NAMES[] = {"EXTRASUNNY", "CLEAR", "CLOUDS", "SMOG", "FOGGY", "OVERCAST", "RAIN", "THUNDER", "CLEARING", "NEUTRAL",
                                "SNOW", "BLIZZARD", "SNOWLIGHT", "XMAS", "HALLOWEEN", "RAIN_HALLOWEEN", "SNOW_HALLOWEEN"};
  static Hash hashes[std::size(NAMES)] = {};
  if (!hashes[0])
    for (size_t i = 0; i < std::size(NAMES); i++) hashes[i] = GET_HASH_KEY(NAMES[i]);
  for (size_t i = 0; i < std::size(NAMES); i++)
    if (hashes[i] == h) return NAMES[i];
  return HashKey(h);
}

// "world":{hour, minute, weather (the type it's mostly), from, to, mix (the blend between them, 1 all to), rain (the rain
// and puddle level now), and what the world command last set: set (a weather), transition (s), rainSet, frozen}
std::string WorldState(double now) {
  static std::string out;
  static double next = 0;
  if (now < next) return out;
  next = now + 0.5;
  uint64_t from = 0, to = 0, mixSlot = 0;
  GET_CURR_WEATHER_STATE(&from, &to, &mixSlot);
  float mix = 0;
  std::memcpy(&mix, &mixSlot, sizeof(mix));
  std::string a = WeatherName(static_cast<Hash>(from)), b = WeatherName(static_cast<Hash>(to));
  out = "\"world\":{\"hour\":" + std::to_string(GET_CLOCK_HOURS()) + ",\"minute\":" + std::to_string(GET_CLOCK_MINUTES()) + ",\"weather\":\"" +
        (mix < 0.5f ? a : b) + "\",\"from\":\"" + a + "\",\"to\":\"" + b + "\",\"mix\":" + Num(mix) + ",\"rain\":" + Num(GET_RAIN_LEVEL()) +
        ",\"set\":\"" + g_world.weather + "\",\"transition\":" + Num(g_world.transition) + ",\"rainSet\":" + Num(g_world.rain) +
        ",\"frozen\":" + (g_world.frozen ? "true" : "false") + "}";
  return out;
}

std::string ShadowsState() {
  const Shadows &s = g_shadows;
  return "\"shadows\":{\"set\":" + std::string(s.set ? "true" : "false") + ",\"bounds\":" + Num(s.boundsScale) + ",\"sample\":\"" + s.sample +
         "\",\"aircraft\":" + std::to_string(s.aircraft) + ",\"depth\":" + std::to_string(s.dynamicDepth) + ",\"depthValue\":" +
         Num(s.depthValue) + ",\"tracker\":" + std::to_string(s.tracker) + ",\"timecycle\":\"" + s.timecycle + "\",\"strength\":" +
         Num(s.strength) + "}";
}

// "density":{off (traffic off), set (multipliers held), vehicles, random, parked, peds, scenario}
std::string DensityState() {
  const Density &d = g_density;
  return "\"density\":{\"off\":" + std::string(g_noTraffic ? "true" : "false") + ",\"set\":" + (d.set ? "true" : "false") +
         ",\"vehicles\":" + Num(d.vehicles) + ",\"random\":" + Num(d.random) + ",\"parked\":" + Num(d.parked) + ",\"peds\":" + Num(d.peds) +
         ",\"scenario\":" + Num(d.scenario) + "}";
}

// The traffic setting is carried over a core reload in the game process's environment, so a rebuilt core keeps it
// rather than coming up with traffic on and waiting for the bridge to turn it off again. The loader shuts the old core
// down, starts the new one and ticks it with no frame between, and the first tick sets the sources off again.
constexpr const char *TRAFFIC_ENV = "GTA5OP_TRAFFIC";

void KeepTraffic() {
  const Density &d = g_density;
  char buf[160];
  snprintf(buf, sizeof(buf), "%d %d %g %g %g %g %g", g_noTraffic ? 1 : 0, d.set ? 1 : 0, d.vehicles, d.random, d.parked, d.peds, d.scenario);
  SetEnvironmentVariableA(TRAFFIC_ENV, buf);
}

void TakeTraffic() {
  char buf[160];
  DWORD n = GetEnvironmentVariableA(TRAFFIC_ENV, buf, sizeof(buf));
  if (n == 0 || n >= sizeof(buf)) return;
  int off = 0, set = 0;
  Density d;
  if (sscanf_s(buf, "%d %d %f %f %f %f %f", &off, &set, &d.vehicles, &d.random, &d.parked, &d.peds, &d.scenario) != 7) return;
  d.set = set != 0;
  g_noTraffic = off != 0, g_density = d;
  if (g_noTraffic || d.set) Log(std::string("traffic ") + (g_noTraffic ? "off" : "on") + (d.set ? ", densities held" : "") + ", as the core before had it");
}

// "vehicle":{model (its hash, as gta5op.ini's keys), name, colours [primary, secondary, pearlescent, wheel], dirt, swaps,
// loading (a swap waiting for its model), error (the last swap's)}
std::string VehicleState(double now) {
  static std::string out;
  static double next = 0;
  static Vehicle last = 0;
  static int lastSwaps = -1, lastStep = -1;
  if (now < next && last == g_veh.handle && lastSwaps == g_swap.swaps && lastStep == g_swap.step) return out;
  next = now + 0.5;
  last = g_veh.handle;
  lastSwaps = g_swap.swaps;
  lastStep = g_swap.step;
  uint64_t c[4] = {};
  GET_VEHICLE_COLOURS(g_veh.handle, &c[0], &c[1]);
  GET_VEHICLE_EXTRA_COLOURS(g_veh.handle, &c[2], &c[3]);
  auto colour = [&](int i) { return std::to_string(static_cast<int32_t>(static_cast<uint32_t>(c[i]))); };
  out = "\"vehicle\":{\"model\":\"" + HashKey(g_veh.model) + "\",\"name\":\"" + g_veh.name + "\",\"colours\":[" + colour(0) + "," + colour(1) +
        "," + colour(2) + "," + colour(3) + "],\"dirt\":" + Num(GET_VEHICLE_DIRT_LEVEL(g_veh.handle)) + ",\"swaps\":" + std::to_string(g_swap.swaps) +
        ",\"loading\":" + (g_swap.step ? "true" : "false");
  if (!g_swap.error.empty()) out += ",\"error\":\"" + g_swap.error + "\"";
  out += "}";
  return out;
}

// "mount":{mode, source, pending (the dashcam place still to find), x, y, z (m right, forward and up of the car's
// origin), pitch, yaw (deg, up and left), base [x, y, z] before the jitter, jitter [x, y, z, pitch, yaw]}
std::string MountState() {
  const Mount &m = g_mount;
  return "\"mount\":{\"mode\":\"" + m.mode + "\",\"source\":\"" + g_veh.mountSource + "\",\"pending\":" + (g_veh.dashcamAt > 0 ? "true" : "false") +
         ",\"x\":" + Num(g_veh.mountX) + ",\"y\":" + Num(g_veh.mountY) + ",\"z\":" + Num(g_veh.mountZ) + ",\"pitch\":" + Num(g_camPitch + m.pitch) +
         ",\"yaw\":" + Num(g_camYaw + m.yaw) + ",\"base\":[" + Num(g_veh.baseX) + "," + Num(g_veh.baseY) + "," + Num(g_veh.baseZ) + "],\"jitter\":[" +
         Num(m.dx) + "," + Num(m.dy) + "," + Num(m.dz) + "," + Num(m.pitch) + "," + Num(m.yaw) + "]}";
}

// *** free camera ***

// A camera flown with the mouse and keys (freecam command, F6), for looking around the map. The player (its car, if in
// one) is held frozen, hidden, without collision and invincible above the camera: the game streams the world and its
// collision only around the player. Off puts it back where it was; T puts it on the surface nearest below the camera,
// facing the camera's way, and ends the camera as off does.
struct FreeCam {
  bool on = false, hud = true, day = false;
  Cam cam = 0;
  float x = 0, y = 0, z = 0, heading = 0, pitch = 0, fov = 50;
  float speed = 10;  // m/s, before shift (x4) and alt (x0.25)
  float sens = 8;    // degrees per unit of the game's mouse look value
  Entity held = 0;
  Vector3 from{};
  float fromHeading = 0;
  bool parked = false;       // the park command had it hidden and frozen: left that way
  int hour = 0, minute = 0;  // the clock before day
  // synthetic input (tests): forward, right, up (-1..1) and yaw, pitch (deg/s), until inputUntil
  float inF = 0, inR = 0, inU = 0, inYaw = 0, inPitch = 0;
  double inputUntil = 0;
  Entity restoring = 0;  // put back, held frozen until the game has its collision there
  double restoreUntil = 0;
  bool landing = false;  // the car was put down by T a little over the ground: set on its wheels once let go
  double lockUntil = 0;  // held by a script (freecam lock=secs): the keys and mouse neither move it nor end it
} g_free;
std::atomic<int> g_freeToggles{0}, g_freeOffs{0}, g_freeSpeedSteps{0}, g_freeLands{0};
bool g_safe = false;  // the "safe" message: the player left be and not to be killed
bool g_parked = false;  // the park command's state

void FreeCamDay(bool on) {
  if (on == g_free.day) return;
  if (on) {
    g_free.hour = GET_CLOCK_HOURS(), g_free.minute = GET_CLOCK_MINUTES();
    SET_CLOCK_TIME(12, 0, 0);
    PAUSE_CLOCK(TRUE);
    SET_WEATHER_TYPE_NOW_PERSIST("EXTRASUNNY");
    SET_OVERRIDE_WEATHER("EXTRASUNNY");
  } else {
    SET_CLOCK_TIME(g_free.hour, g_free.minute, 0);
    PAUSE_CLOCK(g_world.frozen);
    CLEAR_OVERRIDE_WEATHER();
    if (!g_world.weather.empty()) SET_WEATHER_TYPE_NOW_PERSIST(g_world.weather.c_str()), SET_OVERRIDE_WEATHER(g_world.weather.c_str());
    else CLEAR_WEATHER_TYPE_PERSIST();
  }
  g_free.day = on;
}

void FreeCamOn() {
  if (g_free.on) return;
  Ped ped = PLAYER_PED_ID();
  g_top.on = false;  // one script camera at a time
  ortho::BoxOff(Log);
  g_free.held = g_veh.handle ? static_cast<Entity>(g_veh.handle) : static_cast<Entity>(ped);
  if (g_free.restoring == g_free.held) g_free.restoring = 0, g_free.landing = false;
  g_free.from = GET_ENTITY_COORDS(g_free.held, TRUE);
  g_free.fromHeading = GET_ENTITY_HEADING(g_free.held);
  g_free.parked = g_parked;
  FREEZE_ENTITY_POSITION(g_free.held, TRUE);
  SET_ENTITY_COLLISION(g_free.held, FALSE, FALSE);
  SET_ENTITY_VISIBLE(g_free.held, FALSE, FALSE);
  SET_ENTITY_VISIBLE(ped, FALSE, FALSE);
  SET_ENTITY_INVINCIBLE(ped, TRUE);
  SET_PLAYER_INVINCIBLE(PLAYER_ID(), TRUE);
  Vector3 p = GET_GAMEPLAY_CAM_COORD(), r = GET_GAMEPLAY_CAM_ROT(2);
  g_free.x = p.x, g_free.y = p.y, g_free.z = p.z, g_free.pitch = r.x, g_free.heading = r.z;
  g_free.cam = CREATE_CAM("DEFAULT_SCRIPTED_CAMERA", FALSE);
  SET_CAM_NEAR_CLIP(g_free.cam, 0.1f);
  SET_CAM_MOTION_BLUR_STRENGTH(g_free.cam, 0.0f);
  g_free.on = true;
}

void FreeCamOff(double now, bool shutdown) {
  if (!g_free.on) return;
  if (g_free.cam && DOES_CAM_EXIST(g_free.cam)) SET_CAM_ACTIVE(g_free.cam, FALSE), DESTROY_CAM(g_free.cam, FALSE);
  if (!g_cam && !g_top.shown) RENDER_SCRIPT_CAMS(FALSE, FALSE, 0, TRUE, FALSE, 0), g_rendering = false;
  CLEAR_FOCUS();
  Ped ped = PLAYER_PED_ID();
  Entity e = g_free.held;
  if (DOES_ENTITY_EXIST(e)) {
    SET_ENTITY_COORDS(e, g_free.from.x, g_free.from.y, g_free.from.z, FALSE, FALSE, FALSE, FALSE);
    SET_ENTITY_HEADING(e, g_free.fromHeading);
    if (!g_free.parked) {
      SET_ENTITY_COLLISION(e, TRUE, TRUE);
      SET_ENTITY_VISIBLE(e, TRUE, FALSE);
      SET_ENTITY_VISIBLE(ped, TRUE, FALSE);
      // unfrozen before its ground has streamed in, it would fall through
      if (shutdown) FREEZE_ENTITY_POSITION(e, FALSE);
      else g_free.restoring = e, g_free.restoreUntil = now + 10;
    }
  }
  SET_ENTITY_INVINCIBLE(ped, FALSE);
  SET_PLAYER_INVINCIBLE(PLAYER_ID(), FALSE);
  FreeCamDay(false);
  g_free.on = false, g_free.cam = 0, g_free.inputUntil = 0;
  Log("freecam off");
}

// T: off, with the player (in its car) put on the surface nearest below the camera, a deck rather than the road under
// it, facing the camera's heading; the camera stays on if nothing below has its collision loaded
void FreeCamLand(double now) {
  float ground = 0;
  if (!GET_GROUND_Z_FOR_3D_COORD(g_free.x, g_free.y, g_free.z, &ground, FALSE, FALSE)) {
    Log("freecam: no ground under the camera at " + Num(g_free.x) + "," + Num(g_free.y) + "," + Num(g_free.z));
    return;
  }
  g_free.from.x = g_free.x, g_free.from.y = g_free.y, g_free.from.z = ground + 1.0f;
  g_free.fromHeading = g_free.heading;
  g_free.landing = g_free.held == static_cast<Entity>(g_veh.handle) && !g_free.parked;
  Log("freecam: landing at " + Num(g_free.x) + "," + Num(g_free.y) + "," + Num(ground) + " heading " + Num(g_free.heading));
  FreeCamOff(now, false);
}

void UpdateFreeCam(double now, float dt) {
  if (g_free.restoring) {
    Entity e = g_free.restoring;
    REQUEST_COLLISION_AT_COORD(g_free.from.x, g_free.from.y, g_free.from.z);
    if (!DOES_ENTITY_EXIST(e)) g_free.restoring = 0;
    else if (HAS_COLLISION_LOADED_AROUND_ENTITY(e) || now >= g_free.restoreUntil) {
      FREEZE_ENTITY_POSITION(e, FALSE);
      if (g_free.landing) SET_VEHICLE_ON_GROUND_PROPERLY(e, 5.0f);
      g_free.restoring = 0, g_free.landing = false;
      Log("freecam: player released");
    }
  }
  int toggles = g_freeToggles.exchange(0), offs = g_freeOffs.exchange(0), steps = g_freeSpeedSteps.exchange(0), lands = g_freeLands.exchange(0);
  bool locked = g_free.on && now < g_free.lockUntil;
  if (locked) toggles = offs = steps = lands = 0;
  if (g_free.on && lands) FreeCamLand(now);
  if (g_free.on && (offs || toggles % 2)) return FreeCamOff(now, false);
  if (!g_free.on && toggles % 2) FreeCamOn(), Log("freecam on (key) at " + Num(g_free.x) + "," + Num(g_free.y) + "," + Num(g_free.z));
  if (!g_free.on) return;
  if (g_top.on) g_top.on = false, Log("topcam off: freecam on");

  DISABLE_ALL_CONTROL_ACTIONS(0);
  ENABLE_CONTROL_ACTION(0, INPUT_FRONTEND_PAUSE, TRUE);
  ENABLE_CONTROL_ACTION(0, INPUT_FRONTEND_PAUSE_ALTERNATE, TRUE);
  bool test = now < g_free.inputUntil;
  if (!IS_PAUSE_MENU_ACTIVE() && !g_typing) {
    // the mouse's value is its movement this frame; a stick's is a rate
    float look = IS_USING_KEYBOARD_AND_MOUSE(0) ? g_free.sens : 120.0f * dt;
    if (!locked) {
      g_free.heading -= GET_DISABLED_CONTROL_NORMAL(0, INPUT_LOOK_LR) * look;
      g_free.pitch -= GET_DISABLED_CONTROL_NORMAL(0, INPUT_LOOK_UD) * look;
    }
    if (test) g_free.heading += g_free.inYaw * dt, g_free.pitch += g_free.inPitch * dt;
    g_free.heading = WrapDeg(g_free.heading);
    g_free.pitch = std::clamp(g_free.pitch, -89.0f, 89.0f);

    if (!locked) steps += IS_DISABLED_CONTROL_JUST_PRESSED(0, INPUT_CURSOR_SCROLL_UP) - IS_DISABLED_CONTROL_JUST_PRESSED(0, INPUT_CURSOR_SCROLL_DOWN);
    if (steps) g_free.speed = std::clamp(g_free.speed * std::pow(1.25f, static_cast<float>(steps)), 0.5f, 500.0f);
    float f = 0, r = 0, u = 0, mult = 1;
    if (GameFocused() && !locked) {
      auto down = [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; };
      f = static_cast<float>(down('W') - down('S'));
      r = static_cast<float>(down('D') - down('A'));
      u = static_cast<float>((down(VK_SPACE) || down('E')) - (down(VK_CONTROL) || down('Q')));
      mult = down(VK_SHIFT) ? 4.0f : down(VK_MENU) ? 0.25f : 1.0f;
    }
    if (test) f += g_free.inF, r += g_free.inR, u += g_free.inU;
    float h = g_free.heading * 3.14159265f / 180, p = g_free.pitch * 3.14159265f / 180, len = std::hypot(f, r);
    if (len > 1) f /= len, r /= len;
    // heading 0 looks north (+y), 90 west; forward follows the pitch
    float step = g_free.speed * mult * dt;
    float vx = (-std::sin(h) * std::cos(p) * f + std::cos(h) * r) * step, vy = (std::cos(h) * std::cos(p) * f + std::sin(h) * r) * step,
          vz = (std::sin(p) * f + std::clamp(u, -1.0f, 1.0f)) * step;
    g_free.x += vx, g_free.y += vy, g_free.z += vz;
    SET_FOCUS_POS_AND_VEL(g_free.x, g_free.y, g_free.z, dt > 0 ? vx / dt : 0, dt > 0 ? vy / dt : 0, dt > 0 ? vz / dt : 0);
  }
  if (locked) DrawText("Claude is using the camera (" + std::to_string(static_cast<int>(g_free.lockUntil - now) + 1) + " s)", 0.985f, 0.05f, 0.5f, 255, 210, 80);
  SET_CAM_FOV(g_free.cam, g_free.fov);
  SET_CAM_COORD(g_free.cam, g_free.x, g_free.y, g_free.z);
  SET_CAM_ROT(g_free.cam, g_free.pitch, 0.0f, g_free.heading, 2);
  if (!IS_CAM_RENDERING(g_free.cam)) {
    SET_CAM_ACTIVE(g_free.cam, TRUE);
    RENDER_SCRIPT_CAMS(TRUE, FALSE, 0, TRUE, FALSE, 0);
    g_rendering = true;
  }
  Entity e = g_free.held;
  if (DOES_ENTITY_EXIST(e)) {
    Vector3 at = GET_ENTITY_COORDS(e, TRUE);
    if (std::hypot(at.x - g_free.x, at.y - g_free.y, at.z - g_free.z - 20) > 30)
      SET_ENTITY_COORDS(e, g_free.x, g_free.y, g_free.z + 20, FALSE, FALSE, FALSE, FALSE);
  }
  HIDE_HUD_AND_RADAR_THIS_FRAME();
  if (g_free.hud) {
    char line[160];
    snprintf(line, sizeof(line), "freecam %.1f, %.1f, %.1f  heading %.0f  pitch %.0f  speed %.1f m/s", g_free.x, g_free.y, g_free.z, g_free.heading,
             g_free.pitch, g_free.speed);
    DrawText(line, 0.985f, 0.015f, 0.38f, 255, 255, 255);
    // the game cuts a text component at 99 characters
    DrawText("WASD, mouse, Space/E up, Ctrl/Q down, Shift x4, Alt x0.25, wheel/+/- speed, T land here, F6 off", 0.985f, 0.045f, 0.3f, 200, 200, 200);
  }
}

// look input faked for tests (freelook command): the look controls' values, -1..1, until then
struct LookTest {
  float lr = 0, ud = 0;
  double until = 0;
} g_lookTest;

std::string FreeCamState() {
  return "\"freecam\":{\"on\":true,\"x\":" + Num(g_free.x) + ",\"y\":" + Num(g_free.y) + ",\"z\":" + Num(g_free.z) + ",\"heading\":" +
         Num(g_free.heading) + ",\"pitch\":" + Num(g_free.pitch) + ",\"speed\":" + Num(g_free.speed) + ",\"fov\":" + Num(g_free.fov) +
         ",\"day\":" + (g_free.day ? "true" : "false") + "}";
}

// The game's water at a grid of points (waterprobe command), a few ms of probes a frame: per point the water surface
// height, "-" for none or "b" for blocked, as text rows from y0 north, columns from x0 east. The water tests answer
// anywhere on the map; the bed (shape tests) only where the collision has streamed in, near the player.
struct WaterProbe {
  bool on = false;
  std::string id, path;
  char method = 'v';
  float x0 = 0, y0 = 0, step = 1, z = 0, zd = 0, bed = 0;
  int nx = 0, ny = 0, flags = 0, k = 0, wet = 0, frames = 0, retries = 0;
  double budget = 0.004, busy = 0, started = 0;
  std::string out;
} g_wprobe;

std::string WaterAt(const WaterProbe &w, float x, float y) {
  float h = 0;
  int r = 0;
  Vector3 p{};
  switch (w.method) {
    case 'v': r = TEST_VERTICAL_PROBE_AGAINST_ALL_WATER(x, y, w.z, w.flags, &h); break;
    case 's': r = TEST_PROBE_AGAINST_ALL_WATER(x, y, w.z, x, y, w.z - w.zd, w.flags, &p), h = p.z; break;
    case 'p': r = TEST_PROBE_AGAINST_WATER(x, y, w.z, x, y, w.z - w.zd, &p) ? 1 : 0, h = p.z; break;
    case 'h': r = GET_WATER_HEIGHT(x, y, w.z, &h) ? 1 : 0; break;
    default: r = GET_WATER_HEIGHT_NO_WAVES(x, y, w.z, &h) ? 1 : 0; break;
  }
  if (r == 1) {
    char buf[40];
    int len = snprintf(buf, sizeof(buf), "%.3f", h);
    if (w.bed > 0) {
      // the bed: map and object collision straight down from just over the surface (water isn't collision; a deck
      // over the water is above the start)
      int test = START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE(x, y, h + 0.05f, x, y, h - w.bed, 1 | 16, g_veh.handle, 7);
      BOOL hit = FALSE;
      Vector3 end{}, normal{};
      Entity e = 0;
      int s = GET_SHAPE_TEST_RESULT(test, &hit, &end, &normal, &e);
      if (s != 2) snprintf(buf + len, sizeof(buf) - len, "/f");
      else if (hit) snprintf(buf + len, sizeof(buf) - len, "/%.3f", end.z);
      else snprintf(buf + len, sizeof(buf) - len, "/-");
    }
    return buf;
  }
  return r == 0 ? "-" : r == 2 ? "b" : "?" + std::to_string(r);
}

void UpdateWaterProbe(double now) {
  WaterProbe &w = g_wprobe;
  if (!w.on) return;
  double t0 = QpcSeconds();
  int n = w.nx * w.ny;
  for (; w.k < n && QpcSeconds() - t0 < w.budget; w.k++) {
    int i = w.k % w.nx, j = w.k / w.nx;
    std::string v = WaterAt(w, w.x0 + i * w.step, w.y0 + j * w.step);
    // a failed bed test (the game refuses shape tests for a while, a frame's worth or more): the point again next frame
    if (v.size() > 2 && v.compare(v.size() - 2, 2, "/f") == 0 && ++w.retries <= 30) break;
    w.retries = 0;
    w.wet += v[0] != '-' && v[0] != 'b' && v[0] != '?';
    w.out += v;
    w.out += i == w.nx - 1 ? '\n' : ' ';
  }
  w.busy += QpcSeconds() - t0, w.frames++;
  if (w.k < n) return;
  FILE *f = nullptr;
  bool saved = !w.path.empty() && !fopen_s(&f, w.path.c_str(), "wb") && f;
  if (saved) fwrite(w.out.data(), 1, w.out.size(), f), fclose(f);
  Log("waterprobe " + w.id + " done: " + std::to_string(n) + " points, " + std::to_string(w.wet) + " water, " + Num(w.busy * 1000) + " ms probing over " +
      std::to_string(w.frames) + " frames, " + Num(now - w.started) + " s" + (saved ? " to " + w.path : std::string(" (not saved)")));
  w.on = false, w.out.clear(), w.out.shrink_to_fit();
}

// Calm water (waves command): the water override at full strength with no waves or ripples, the deep ocean scaler 0 and
// no wind, held every frame until it's turned off.
bool g_calm = false;

void UpdateCalmWater() {
  if (!g_calm) return;
  WATER_OVERRIDE_SET_STRENGTH(1.0f);
  for (auto set : {WATER_OVERRIDE_SET_SHOREWAVEAMPLITUDE, WATER_OVERRIDE_SET_SHOREWAVEMINAMPLITUDE, WATER_OVERRIDE_SET_SHOREWAVEMAXAMPLITUDE,
                   WATER_OVERRIDE_SET_OCEANNOISEMINAMPLITUDE, WATER_OVERRIDE_SET_OCEANWAVEAMPLITUDE, WATER_OVERRIDE_SET_OCEANWAVEMINAMPLITUDE,
                   WATER_OVERRIDE_SET_OCEANWAVEMAXAMPLITUDE, WATER_OVERRIDE_SET_RIPPLEBUMPINESS, WATER_OVERRIDE_SET_RIPPLEMINBUMPINESS,
                   WATER_OVERRIDE_SET_RIPPLEMAXBUMPINESS, WATER_OVERRIDE_SET_RIPPLEDISTURB})
    set(0.0f);
  SET_DEEP_OCEAN_SCALER(0.0f);
  SET_WIND_SPEED(0.0f);
}

// *** gates ***

// every object in the game's pool (the props that are entities of their own: doors, gates and barrier arms among
// them), into handles; -1 without ScriptHookV's pool walk
int AllObjects(ObjectHandles &handles) {
  using GetAll = int (*)(int *, int);
  static GetAll getAll = [] {
    HMODULE shv = GetModuleHandleW(L"ScriptHookV.dll");
    return shv ? reinterpret_cast<GetAll>(GetProcAddress(shv, "?worldGetAllObjects@@YAHPEAHH@Z")) : nullptr;
  }();
  int size = static_cast<int>(handles.size());
  return getAll ? std::clamp(getAll(handles.data(), size), 0, size) : -1;
}

// Gates, as the map driver knows them (drive.py, gates.json), read as the lights are: the gates command's
// list="id,x,y,z,r[,model|model...];..." names places (the middle of a gate's line, r m round it, and the models that
// are its moving parts once they are known: without them every object there at least GATE_LONG m long is reported,
// which is how they are learnt).
// The state then carries "gates":{"ok":1,"t":clock,"mission":0|1,"g":[[id,[part,...]],...]} for the places within
// GATE_NEAR m of the player, read every GATE_EVERY s, each part
//   [handle, model, kind, x, y, z, pitch, roll, yaw, open, locked, state, static, physics, spin, speed, x0, y0, x1, y1]
//   kind    1 a door in the game's door system (a script registered it); 2 a door object outside it: one that
//           GET_STATE_OF_CLOSEST_DOOR_OF_TYPE has called locked or given an open ratio since it was found; 3 the rest
//           (the game gives 0, 0 for a model that is no door, and for an unlocked door standing shut: a 3 may be either)
//   open    the door's open ratio (0 shut, to 1 or -1)
//   locked  0|1 (kind 1: its door-system state is 1, 2, 4 or 6; else as the game says)
//   state   kind 1: the door-system state (0 unlocked, 1 locked, 2 locked until the player has left, 3 unlocked, 4
//           locked, 5 open and 6 closed for this frame by a script), else null
//   spin    deg/s its rotation changed at since the last reading; speed m/s
//   x0..y1  its model's bounds across and along, in its own frame (m): where it lies, with its place and yaw
// or {"ok":0,"why"} with no list or no way of walking the object pool. The pool is walked once a GATE_FIND s, and only
// with a listed place near; the readings between are of the handles it found.
constexpr float GATE_NEAR = 150.0f;
constexpr double GATE_EVERY = 0.2, GATE_FIND = 1.0;
constexpr size_t GATE_PARTS = 24;
constexpr float GATE_LONG = 1.5f;

struct GatePart {
  Entity e = 0;
  Hash model = 0, door = 0;
  Vector3 rot{};
  double at = 0;
  float spin = 0;
  Vector3 mn{}, mx{};  // its model's bounds
  bool door2 = false;  // has answered as a door outside the door system
};

struct GatePlace {
  int id = 0;
  float x = 0, y = 0, z = 0, r = 0;
  std::vector<Hash> models;
  std::vector<GatePart> parts;
};

struct Gates {
  std::vector<GatePlace> list;
  double nextFind = 0, nextRead = 0;
  std::string out;
} g_gates;

struct DoorReading {
  int kind = 3, locked = -1, state = -1, pending = -1;
  float open = 0, autoDist = 0;
  Hash door = 0;
};

// what the game says of an object as a door; door is its door-system hash where one was found before
DoorReading ReadDoor(Hash model, const Vector3 &p, Hash door) {
  DoorReading d;
  uint64_t h = 0;
  if (!door && DOOR_SYSTEM_FIND_EXISTING_DOOR(p.x, p.y, p.z, model, &h)) door = static_cast<Hash>(h);
  if (door && IS_DOOR_REGISTERED_WITH_SYSTEM(door)) {
    d.kind = 1, d.door = door;
    d.state = DOOR_SYSTEM_GET_DOOR_STATE(door), d.pending = DOOR_SYSTEM_GET_DOOR_PENDING_STATE(door);
    d.open = DOOR_SYSTEM_GET_OPEN_RATIO(door), d.autoDist = DOOR_SYSTEM_GET_AUTOMATIC_DISTANCE(door);
    d.locked = d.state == 1 || d.state == 2 || d.state == 4 || d.state == 6;
    return d;
  }
  // outside the door system: the game answers for the nearest door object of the model, 0 and 0 for a model that is
  // no door
  uint64_t locked = 0;
  float open = 0;
  GET_STATE_OF_CLOSEST_DOOR_OF_TYPE(model, p.x, p.y, p.z, &locked, &open);
  d.locked = static_cast<uint32_t>(locked) != 0, d.open = open;
  if (d.locked || open != 0) d.kind = 2;
  return d;
}

float RotChange(const Vector3 &a, const Vector3 &b) {
  return std::max({std::fabs(WrapDeg(a.x - b.x)), std::fabs(WrapDeg(a.y - b.y)), std::fabs(WrapDeg(a.z - b.z))});
}

// The props round the car, for the map driver to hold against its swept body beyond the rays' reach (the rays keep the
// map's walls, kerbs and buildings, which are not in the pool), as nearby's "objs":[[x, y, z, yaw, model, x0, y0, z0, x1,
// y1, z1, gate], ...]: each object's world place and heading (deg), its model, the model's bounds in its own frame, and
// gate 1 for one at least GATE_LONG long that is a door (in the door system, or read locked or ajar) or has turned
// since an earlier walk (a gate leaf, an arm). The OBJS_MAX nearest within OBJS_NEAR m and OBJS_LEVEL m up or down;
// not one attached to something (carried, towed), hidden, with its collision off, or over OBJS_BIG m long. The pool is
// walked once an OBJS_EVERY s, and the list kept as text between.
constexpr float OBJS_NEAR = 150.0f, OBJS_LEVEL = 30.0f, OBJS_BIG = 25.0f, OBJS_TURN_DEG = 2.0f;
constexpr size_t OBJS_MAX = 256;
constexpr double OBJS_EVERY = 1.0;

std::string ObjsNearby(double now, const Vector3 &at) {
  static std::string out;
  static double next = 0;
  if (now < next) return out;
  next = now + OBJS_EVERY;
  static ObjectHandles handles;
  int n = AllObjects(handles);
  if (n < 0) return out = "";
  struct Prop {
    float d2;
    Entity e;
    Vector3 p;
  };
  static std::vector<Prop> props;
  props.clear();
  for (int i = 0; i < n; i++) {
    Entity e = handles[i];
    if (!DOES_ENTITY_EXIST(e)) continue;
    Vector3 p = GET_ENTITY_COORDS(e, FALSE);
    float dx = p.x - at.x, dy = p.y - at.y, d2 = dx * dx + dy * dy;
    if (d2 > OBJS_NEAR * OBJS_NEAR || std::fabs(p.z - at.z) > OBJS_LEVEL) continue;
    props.push_back({d2, e, p});
  }
  std::sort(props.begin(), props.end(), [](const Prop &a, const Prop &b) { return a.d2 < b.d2; });
  static std::unordered_map<Hash, std::pair<Vector3, Vector3>> dims;
  static std::unordered_map<int, std::pair<Vector3, bool>> long_parts;  // each long one's rotation at the last walk, and whether it is a gate
  std::unordered_map<int, std::pair<Vector3, bool>> parts;
  std::string list;
  size_t kept = 0;
  for (const Prop &o : props) {
    if (kept >= OBJS_MAX) break;
    if (IS_ENTITY_ATTACHED(o.e) || !IS_ENTITY_VISIBLE(o.e) || GET_ENTITY_COLLISION_DISABLED(o.e)) continue;
    Hash model = GET_ENTITY_MODEL(o.e);
    auto it = dims.find(model);
    if (it == dims.end()) {
      Vector3 mn{}, mx{};
      GET_MODEL_DIMENSIONS(model, &mn, &mx);
      it = dims.emplace(model, std::make_pair(mn, mx)).first;
    }
    const auto &[mn, mx] = it->second;
    float wide = mx.x - mn.x, length = mx.y - mn.y;
    if (wide <= 0 || length <= 0 || mx.z <= mn.z || std::max(wide, length) > OBJS_BIG) continue;
    bool gate = false;
    if (std::max(wide, length) >= GATE_LONG) {
      Vector3 rot = GET_ENTITY_ROTATION(o.e, 2);
      auto was = long_parts.find(o.e);
      gate = was != long_parts.end() && (was->second.second || RotChange(was->second.first, rot) > OBJS_TURN_DEG);
      if (!gate) gate = ReadDoor(model, o.p, 0).kind != 3;
      parts[o.e] = {rot, gate};
    }
    char buf[220];
    snprintf(buf, sizeof(buf), "[%.2f,%.2f,%.2f,%.1f,%u,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%d]", o.p.x, o.p.y, o.p.z, GET_ENTITY_HEADING(o.e), static_cast<unsigned>(model), mn.x, mn.y, mn.z,
             mx.x, mx.y, mx.z, gate ? 1 : 0);
    if (!list.empty()) list += ",";
    list += buf;
    kept++;
  }
  long_parts = std::move(parts);
  return out = list;
}

void FindGateParts(const Vector3 &at) {
  bool any = false;
  for (GatePlace &g : g_gates.list) {
    bool inReach = std::hypot(g.x - at.x, g.y - at.y) < GATE_NEAR;
    if (!inReach) g.parts.clear();
    std::erase_if(g.parts, [](const GatePart &p) { return !DOES_ENTITY_EXIST(p.e); });
    any |= inReach;
  }
  if (!any) return;
  static ObjectHandles handles;
  int n = AllObjects(handles);
  for (int i = 0; i < n; i++) {
    Entity e = handles[i];
    if (!DOES_ENTITY_EXIST(e)) continue;
    Vector3 p = GET_ENTITY_COORDS(e, FALSE);
    for (GatePlace &g : g_gates.list) {
      if (std::hypot(g.x - p.x, g.y - p.y) > g.r || std::fabs(g.z - p.z) > 8.0f || std::hypot(g.x - at.x, g.y - at.y) >= GATE_NEAR) continue;
      if (g.parts.size() >= GATE_PARTS || std::any_of(g.parts.begin(), g.parts.end(), [&](const GatePart &q) { return q.e == e; })) continue;
      Hash model = GET_ENTITY_MODEL(e);
      if (!g.models.empty() && std::find(g.models.begin(), g.models.end(), model) == g.models.end()) continue;
      GatePart part;
      part.e = e, part.model = model;
      GET_MODEL_DIMENSIONS(model, &part.mn, &part.mx);
      // with no models named, only what is long enough to bar a lane: a busy place has more posts, cones and lamps than GATE_PARTS
      if (g.models.empty() && std::max(part.mx.x - part.mn.x, part.mx.y - part.mn.y) < GATE_LONG) continue;
      g.parts.push_back(part);
    }
  }
}

std::string GatesState(double now) {
  Gates &G = g_gates;
  if (G.list.empty()) return "\"gates\":{\"ok\":0,\"why\":\"no list\"}";
  if (now < G.nextRead && !G.out.empty()) return G.out;
  G.nextRead = now + GATE_EVERY;
  static ObjectHandles none;
  static const bool pool = AllObjects(none) >= 0;
  if (!pool) return G.out = "\"gates\":{\"ok\":0,\"why\":\"no object pool walk (ScriptHookV)\"}";
  Vector3 at = GET_ENTITY_COORDS(PLAYER_PED_ID(), FALSE);
  if (now >= G.nextFind) {
    G.nextFind = now + GATE_FIND;
    FindGateParts(at);
  }
  std::string list;
  char buf[400];
  for (GatePlace &g : G.list) {
    if (std::hypot(g.x - at.x, g.y - at.y) >= GATE_NEAR) continue;
    std::string parts;
    for (GatePart &p : g.parts) {
      if (!DOES_ENTITY_EXIST(p.e)) continue;
      Vector3 q = GET_ENTITY_COORDS(p.e, FALSE), rot = GET_ENTITY_ROTATION(p.e, 2);
      if (p.at > 0 && now > p.at) p.spin = RotChange(rot, p.rot) / static_cast<float>(now - p.at);
      p.rot = rot, p.at = now;
      DoorReading d = ReadDoor(p.model, q, p.door);
      p.door = d.door;
      if (d.kind == 2) p.door2 = true;
      else if (d.kind == 3 && p.door2) d.kind = 2;
      std::string open = Num(d.open), locked = std::to_string(d.locked);
      std::string state = d.state < 0 ? "null" : std::to_string(d.state);
      snprintf(buf, sizeof(buf), "%s[%d,\"0x%08X\",%d,%.2f,%.2f,%.2f,%.1f,%.1f,%.1f,%s,%s,%s,%d,%d,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f]", parts.empty() ? "" : ",", p.e, p.model, d.kind,
               q.x, q.y, q.z, rot.x, rot.y, rot.z, open.c_str(), locked.c_str(), state.c_str(),
               IS_ENTITY_STATIC(p.e) ? 1 : 0, DOES_ENTITY_HAVE_PHYSICS(p.e) ? 1 : 0, p.spin, GET_ENTITY_SPEED(p.e), p.mn.x, p.mn.y, p.mx.x, p.mx.y);
      parts += buf;
    }
    list += (list.empty() ? "" : ",") + ("[" + std::to_string(g.id) + ",[" + parts + "]]");
  }
  return G.out = "\"gates\":{\"ok\":1,\"t\":" + Num(now) + ",\"mission\":" + (GET_MISSION_FLAG() ? "1" : "0") + ",\"g\":[" + list + "]}";
}

// the gates command's list
void SetGates(const std::string &text) {
  std::vector<GatePlace> list;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ';')) {
    GatePlace g;
    char models[256] = "";
    if (sscanf_s(item.c_str(), "%d,%f,%f,%f,%f,%255s", &g.id, &g.x, &g.y, &g.z, &g.r, models, static_cast<unsigned>(sizeof(models))) < 5) continue;
    std::stringstream ms(models);
    std::string model;
    while (std::getline(ms, model, '|'))
      if (!model.empty()) g.models.push_back(static_cast<Hash>(std::strtoul(model.c_str(), nullptr, 0)));
    // a place kept from the list before keeps the parts found for it
    for (GatePlace &old : g_gates.list)
      if (old.id == g.id && old.x == g.x && old.y == g.y && old.r == g.r && old.models == g.models) g.parts = std::move(old.parts);
    list.push_back(std::move(g));
  }
  g_gates.list = std::move(list);
  g_gates.nextFind = g_gates.nextRead = 0;
  g_gates.out.clear();
}

// The gateprobe command: every object within r m of a place, one log line each, with more than the state carries (its
// model's size, whether a script owns it, the door system's pending state and automatic distance): for finding out
// what a gate is made of.
void GateProbe(const std::string &id, float x, float y, float z, float r) {
  static ObjectHandles handles;
  int n = AllObjects(handles), found = 0;
  for (int i = 0; i < n; i++) {
    Entity e = handles[i];
    if (!DOES_ENTITY_EXIST(e)) continue;
    Vector3 p = GET_ENTITY_COORDS(e, FALSE);
    if (std::hypot(x - p.x, y - p.y) > r || std::fabs(z - p.z) > 8.0f) continue;
    Hash model = GET_ENTITY_MODEL(e);
    Vector3 rot = GET_ENTITY_ROTATION(e, 2), mn{}, mx{};
    GET_MODEL_DIMENSIONS(model, &mn, &mx);
    DoorReading d = ReadDoor(model, p, 0);
    char buf[420];
    snprintf(buf, sizeof(buf), "gateprobe %s: handle %d model 0x%08X kind %d at %.2f,%.2f,%.2f rot %.1f,%.1f,%.1f size %.2f,%.2f,%.2f..%.2f,%.2f,%.2f static %d physics %d mission %d "
             "door 0x%08X state %d pending %d open %.3f locked %d auto %.2f",
             id.c_str(), e, model, d.kind, p.x, p.y, p.z, rot.x, rot.y, rot.z, mn.x, mn.y, mn.z, mx.x, mx.y, mx.z, IS_ENTITY_STATIC(e) ? 1 : 0,
             DOES_ENTITY_HAVE_PHYSICS(e) ? 1 : 0, IS_ENTITY_A_MISSION_ENTITY(e) ? 1 : 0, d.door, d.state, d.pending, d.open, d.locked, d.autoDist);
    Log(buf);
    found++;
  }
  Log("gateprobe " + id + ": " + std::to_string(found) + " of " + std::to_string(n) + " objects within " + Num(r) + " m of " + Num(x) + "," + Num(y) + "," + Num(z));
}

void Publish(double now, bool inVehicle) {
  std::ostringstream s;
  s << "{\"t\":" << Num(now) << ",\"inVehicle\":" << (inVehicle ? "true" : "false") << ",\"paused\":" << (IS_PAUSE_MENU_ACTIVE() ? "true" : "false")
    << ",\"engagePresses\":" << g_engagePresses.load() << ",\"markPresses\":" << g_markPresses.load() << ",\"rulesPresses\":" << g_rulesPresses.load() << ",\"trafficPresses\":" << g_trafficPresses.load() << ",\"testPresses\":" << g_testPresses.load() << ",\"reportPresses\":" << g_reportPresses.load() << ",\"modePresses\":" << g_modePresses.load() << MarkState() << RecState(now) << ",\"leftPresses\":" << g_leftCount.load()
    << ",\"rightPresses\":" << g_rightCount.load() << ",\"speedUpPresses\":" << g_speedUp.presses
    << ",\"speedDownPresses\":" << g_speedDown.presses << ",\"speedUp5Presses\":" << g_speedUp.presses5
    << ",\"speedDown5Presses\":" << g_speedDown.presses5 << ",\"resets\":" << g_m.resets;
  if (!inVehicle) {  // on foot: where the player stands, so the map overlay and flags work without a car
    Ped ped = PLAYER_PED_ID();
    s << ",\"heading\":" << Num(GET_ENTITY_HEADING(ped)) << ",\"pos\":" << Vec(GET_ENTITY_COORDS(ped, TRUE));
  }
  if (inVehicle) {
    s << ",\"vEgo\":" << Num(g_m.v) << ",\"aMeas\":" << Num(g_m.aMeas) << ",\"yawRate\":" << Num(g_m.yawRate)
      << ",\"heading\":" << Num(g_m.heading) << ",\"pitch\":" << Num(g_m.pitch) << ",\"roll\":" << Num(g_m.roll) << ",\"grade\":" << Num(g_m.grade) << ",\"bank\":" << Num(g_m.bank)
      << ",\"wheelBase\":" << Num(g_veh.wheelBase) << ",\"steerCurvature\":" << Num(SteerCurvature()) << ",\"pos\":" << Vec(g_m.pos) << ",\"rotVel\":" << Vec(g_m.rotVel)
      << ",\"steerBone\":" << Vec(g_m.steerBone) << ",\"street\":\"" << Street(now) << "\""
      << ",\"indicator\":" << (g_indicator == 1 ? "\"left\"" : g_indicator == 2 ? "\"right\"" : "null")
      << ",\"user\":{\"steer\":" << Num(g_user.steer) << ",\"gas\":" << (g_user.gas ? "true" : "false") << ",\"brake\":" << (g_user.brake ? "true" : "false") << "}"
      << ",\"out\":{\"steer\":" << Num(g_ctl.steerOut) << ",\"throttle\":" << Num(g_ctl.throttleOut) << ",\"brake\":" << Num(g_ctl.brakeOut)
      << ",\"latI\":" << Num(g_ctl.latI) << ",\"curvGain\":" << Num(g_curvGain.At(g_m.v)) << ",\"curvGainLow\":" << Num(g_curvGain.low)
      << ",\"gainSchedule\":" << (g_curvGain.schedule ? "true" : "false") << ",\"lonI\":" << Num(g_ctl.lonI) << ",\"hold\":" << (g_ctl.holding ? "true" : "false")
      << ",\"gear\":" << g_ctl.gear << ",\"brakeLights\":" << (g_ctl.braking ? "true" : "false")
      << ",\"grip\":" << (now < g_ctl.gripUntil ? "true" : "false") << ",\"gripCuts\":" << g_ctl.gripCuts
      << ",\"climbCap\":" << (g_ctl.climbCap ? "true" : "false") << "}"
      << ",\"allWheels\":" << (g_m.allWheels ? "true" : "false")
      << ",\"collisions\":" << g_m.collisions << ",\"bodyHealth\":" << Num(g_m.bodyHealth)
      << ",\"camHeight\":" << Num(CameraHeight(now)) << ",\"vehicleAhead\":" << Num(VehicleAhead(now));
    float ahead = 0, left = 0, speed = 0;
    for (const std::string &part : {Route(now), Lane(now), Traffic(now), Nearby(now),AiState(g_veh.handle), VehicleState(now), MountState(), DebugState(now), TopCamState(), PinsState(), "\"ortho\":" + ortho::Stats(),
                                    GpsState(), DirectionsState(now)})
      if (!part.empty()) s << "," << part;
    if (LeadTruth(ahead, left, speed)) s << ",\"lead\":{\"ahead\":" << Num(ahead) << ",\"left\":" << Num(left) << ",\"v\":" << Num(speed) << "}";
  }
  if (g_free.on) s << "," << FreeCamState();
  s << ",\"povLook\":" << povlook::State();
  std::string witness = Witness(now), lights = LightsState(now);
  RecordLights(now, lights, witness);
  LampsStep(now);
  s << "," << WorldState(now) << "," << DensityState() << "," << ShadowsState() << "," << ClockState(now) << "," << witness << "," << lights << "," << LampsState() << "," << GatesState(now)
    << "," << SpawnState() << "," << PluginState() << "}";
  std::lock_guard lk(g_stateMutex);
  g_state = s.str();
}

// *** commands from the bridge ***

// test cars take no damage, so a scrape can't bend a wheel or weaken the engine for the rest of a trip; contacts still
// count (HAS_ENTITY_COLLIDED_WITH_ANYTHING)
void ProtectFromDamage(Vehicle v) {
  SET_ENTITY_INVINCIBLE(v, TRUE);
  SET_VEHICLE_CAN_BE_VISIBLY_DAMAGED(v, FALSE);
  SET_VEHICLE_CAN_BREAK(v, FALSE);
  SET_VEHICLE_TYRES_CAN_BURST(v, FALSE);
  SET_VEHICLE_WHEELS_CAN_BREAK(v, FALSE);
  SET_VEHICLE_ENGINE_CAN_DEGRADE(v, FALSE);
}

void StepSetup(Ped ped, double now) {
  Setup &s = g_setup;
  if (s.step == 1) {
    if (!HAS_MODEL_LOADED(s.model)) {
      if (now - s.t > 10) {
        Log("setup: model didn't load");
        s.step = 0;
      }
      return;
    }
    Vector3 p = GET_ENTITY_COORDS(ped, TRUE);
    float h = GET_ENTITY_HEADING(ped);
    Vehicle v = CREATE_VEHICLE(s.model, p.x, p.y, p.z + 1.0f, h, FALSE, FALSE, FALSE);
    SET_MODEL_AS_NO_LONGER_NEEDED(s.model);
    if (!v) {
      Log("setup: vehicle creation failed");
      s.step = 0;
      return;
    }
    SET_PED_INTO_VEHICLE(ped, v, -1);
    SET_VEHICLE_ENGINE_ON(v, TRUE, TRUE, FALSE);
    ProtectFromDamage(v);
    s.step = std::isnan(s.x) ? 0 : 2;
    s.t = now;
  }
  Entity e = IS_PED_IN_ANY_VEHICLE(ped, FALSE) ? GET_VEHICLE_PED_IS_IN(ped, FALSE) : ped;
  if (s.step == 2) {
    if (now - s.t < 0.1) {
      SET_ENTITY_COORDS(e, s.x, s.y, s.z, FALSE, FALSE, FALSE, FALSE);
      FREEZE_ENTITY_POSITION(e, TRUE);
    }
    REQUEST_COLLISION_AT_COORD(s.x, s.y, s.z);
    LOAD_ALL_PATH_NODES(TRUE);
    if (now - s.t > 3) s.step = 3;
  } else if (s.step == 3 && !std::isnan(s.laneX) && !std::isnan(s.laneY) && !std::isnan(s.laneHeading)) {
    FREEZE_ENTITY_POSITION(e, FALSE);
    float z = std::isnan(s.laneZ) ? s.z : s.laneZ;
    SET_ENTITY_COORDS(e, s.laneX, s.laneY, z + 0.5f, FALSE, FALSE, FALSE, FALSE);
    SET_ENTITY_HEADING(e, s.laneHeading);
    if (e != ped) {
      SET_VEHICLE_ON_GROUND_PROPERLY(e, 5.0f);
      if (s.speed > 0) SET_VEHICLE_FORWARD_SPEED(e, s.speed);
    }
    Log("setup: placed in the lane at " + Num(s.laneX) + "," + Num(s.laneY) + "," + Num(z) + " heading " + Num(s.laneHeading));
    s.step = 0;
  } else if (s.step == 3) {
    Vector3 node{};
    float heading = 0;
    FREEZE_ENTITY_POSITION(e, FALSE);
    bool found = false;
    for (int n = 1; n <= 200 && !found; n++) {
      int lanes = 0;
      if (!GET_NTH_CLOSEST_VEHICLE_NODE_WITH_HEADING(s.x, s.y, s.z, n, &node, &heading, &lanes, 1, 3.0f, 0.0f)) break;
      found = lanes >= s.minLanes;
      if (found && s.minLanes) Log("setup: node " + std::to_string(n) + " has " + std::to_string(lanes) + " lanes");
    }
    if (found) {
      // the road's direction nearer the one asked for, and the middle of lane= (from the left) that way
      if (!std::isnan(s.heading) && std::fabs(std::remainder(heading - s.heading, 360.0f)) > 90) heading += 180;
      RoadLanes r;
      if (s.lane >= 0 && RoadLanesAt(node, heading, r)) {
        float shift = r.leftEdge + (std::min(s.lane, r.n - 1) + 0.5f) * LANE_WIDTH - r.right;
        node.x += r.dirY * shift;  // the right of the road's direction (x, y) is (y, -x)
        node.y -= r.dirX * shift;
      }
      SET_ENTITY_COORDS(e, node.x, node.y, node.z + 0.5f, FALSE, FALSE, FALSE, FALSE);
      SET_ENTITY_HEADING(e, heading);
      if (e != ped) {
        SET_VEHICLE_ON_GROUND_PROPERLY(e, 5.0f);
        if (s.speed > 0) SET_VEHICLE_FORWARD_SPEED(e, s.speed);
      }
      Log("setup: placed at " + Num(node.x) + "," + Num(node.y) + "," + Num(node.z) + " heading " + Num(heading));
    } else {
      Log("setup: no road node near the target");
    }
    s.step = 0;
  }
}

void ApplyColours(Vehicle v, const Colours &c) {
  uint64_t slot[4] = {};
  if (c.primary >= 0 || c.secondary >= 0) {
    // the paint command's custom colours would cover the palette's
    CLEAR_VEHICLE_CUSTOM_PRIMARY_COLOUR(v);
    CLEAR_VEHICLE_CUSTOM_SECONDARY_COLOUR(v);
    GET_VEHICLE_COLOURS(v, &slot[0], &slot[1]);
    SET_VEHICLE_COLOURS(v, c.primary >= 0 ? c.primary : static_cast<int>(slot[0] & 0xFFFFFFFF), c.secondary >= 0 ? c.secondary : static_cast<int>(slot[1] & 0xFFFFFFFF));
  }
  if (c.pearl >= 0 || c.wheel >= 0) {
    GET_VEHICLE_EXTRA_COLOURS(v, &slot[2], &slot[3]);
    SET_VEHICLE_EXTRA_COLOURS(v, c.pearl >= 0 ? c.pearl : static_cast<int>(slot[2] & 0xFFFFFFFF), c.wheel >= 0 ? c.wheel : static_cast<int>(slot[3] & 0xFFFFFFFF));
  }
  if (c.dirt >= 0) SET_VEHICLE_DIRT_LEVEL(v, std::min(c.dirt, 15.0f));
}

// Replaces the player's car with one of the swap's model, where it was, facing its way at its speed (or spawns one at the
// player on foot). The old car is deleted.
void StepSwap(Ped ped, double now) {
  Swap &s = g_swap;
  if (s.step != 1) return;
  if (!HAS_MODEL_LOADED(s.model)) {
    if (now - s.t > 10) {
      s.error = "model didn't load";
      Log("vehicle: " + HashKey(s.model) + " didn't load");
      s.step = 0;
    }
    return;
  }
  s.step = 0;
  Vehicle old = IS_PED_IN_ANY_VEHICLE(ped, FALSE) ? GET_VEHICLE_PED_IS_IN(ped, FALSE) : 0;
  Entity at = old ? old : ped;
  Vector3 p = GET_ENTITY_COORDS(at, TRUE);
  float heading = GET_ENTITY_HEADING(at), speed = old ? GET_ENTITY_SPEED_VECTOR(old, TRUE).y : 0.0f;
  // above the old one until it's gone
  Vehicle v = CREATE_VEHICLE(s.model, p.x, p.y, p.z + 4.0f, heading, FALSE, FALSE, FALSE);
  SET_MODEL_AS_NO_LONGER_NEEDED(s.model);
  if (!v) {
    s.error = "vehicle creation failed";
    Log("vehicle: creation failed");
    return;
  }
  SET_ENTITY_AS_MISSION_ENTITY(v, TRUE, TRUE);  // so a later swap can delete it
  SET_VEHICLE_HAS_BEEN_OWNED_BY_PLAYER(v, TRUE);
  SET_PED_INTO_VEHICLE(ped, v, -1);
  if (old && DOES_ENTITY_EXIST(old)) {
    SET_ENTITY_AS_MISSION_ENTITY(old, TRUE, TRUE);
    DELETE_VEHICLE(&old);
  }
  SET_ENTITY_COORDS(v, p.x, p.y, p.z, FALSE, FALSE, FALSE, FALSE);
  SET_ENTITY_HEADING(v, heading);
  SET_VEHICLE_ON_GROUND_PROPERLY(v, 5.0f);
  SET_VEHICLE_ENGINE_ON(v, TRUE, TRUE, FALSE);
  if (speed > 1.0f) SET_VEHICLE_FORWARD_SPEED(v, speed);
  ApplyColours(v, s.colours);
  SetModel3Trim(v, g_cfg.model3Chrome);
  ProtectFromDamage(v);
  // the AI driver's task was for the old car: give it again for this one
  g_ai.tasked = false;
  g_ai.taskedKey.clear();
  s.swaps++;
  s.error.clear();
  Log("vehicle: swapped to " + HashKey(s.model) + " at " + Vec(p) + ", speed " + Num(speed));
}

void RemoveLead() {
  // the game deletes only entities a script owns
  if (g_lead.driver && DOES_ENTITY_EXIST(g_lead.driver)) {
    SET_ENTITY_AS_MISSION_ENTITY(g_lead.driver, TRUE, TRUE);
    DELETE_PED(&g_lead.driver);
  }
  if (g_lead.veh && DOES_ENTITY_EXIST(g_lead.veh)) {
    SET_ENTITY_AS_MISSION_ENTITY(g_lead.veh, TRUE, TRUE);
    DELETE_VEHICLE(&g_lead.veh);
  }
  g_lead.veh = g_lead.driver = 0;
}

// *** obstacles the map driver places (spawn, despawn) ***
//
// {"type": "spawn", "id": n, "model": a name or 0x hash, "x", "y", "z", "heading", "frozen": 0|1, "hazards": 0|1,
// "engineOff": 0|1}: a prop or a vehicle (by its model) set down on the ground there, kept until the despawn command
// ({"type": "despawn", "id": n} or {"all": 1}), the link to the bridge going or coming, or the core unloading. The
// driver's id is kept (none: the next of the plugin's own). Never within SPAWN_GATE_M of a gate the gates command
// listed. Script-owned only so they can be deleted: not the player's, no blip, locked so no ped drives one off. The
// state's "spawned":{"next", "p":[[id, model, vehicle 0|1, x, y, z, heading], ...], "f":[[id, why], ...]} says where
// each one is now (a pushed cone moves) and the last refusals.
struct SpawnAsk {
  int id = 0;
  Hash model = 0;
  Vector3 at{};
  float heading = 0;
  bool frozen = false, hazards = false, engineOff = false;
  double t = 0;
};
struct Placed {
  int id = 0;
  Entity e = 0;
  Hash model = 0;
  bool vehicle = false;
};
struct Spawns {
  std::vector<SpawnAsk> asks;
  std::vector<Placed> placed;
  std::deque<std::pair<int, std::string>> failed;
  int next = 1;
} g_spawn;
constexpr float SPAWN_GATE_M = 25.0f;
constexpr size_t SPAWN_MAX = 32, SPAWN_FAILED = 8;
constexpr double SPAWN_LOAD_S = 10.0;

bool IsPlaced(Entity e) {
  return std::any_of(g_spawn.placed.begin(), g_spawn.placed.end(), [e](const Placed &p) { return p.e == e; });
}

void SpawnFail(int id, const std::string &why) {
  g_spawn.failed.push_back({id, why});
  while (g_spawn.failed.size() > SPAWN_FAILED) g_spawn.failed.pop_front();
  Log("spawn " + std::to_string(id) + ": " + why);
}

void DeletePlaced(Placed &p) {
  if (!DOES_ENTITY_EXIST(p.e)) return;
  SET_ENTITY_AS_MISSION_ENTITY(p.e, TRUE, TRUE);
  if (p.vehicle) DELETE_VEHICLE(&p.e);
  else DELETE_OBJECT(&p.e);
  if (p.e && DOES_ENTITY_EXIST(p.e)) SET_ENTITY_AS_NO_LONGER_NEEDED(&p.e);  // the game clears it once it can
}

void Despawn(int id) {
  std::erase_if(g_spawn.asks, [id](const SpawnAsk &a) { return a.id == id; });
  for (Placed &p : g_spawn.placed)
    if (p.id == id) DeletePlaced(p);
  std::erase_if(g_spawn.placed, [id](const Placed &p) { return p.id == id; });
}

void DespawnAll(const char *why) {
  if (g_spawn.placed.empty() && g_spawn.asks.empty()) return;
  for (Placed &p : g_spawn.placed) DeletePlaced(p);
  Log("despawned " + std::to_string(g_spawn.placed.size()) + " placed (" + why + ")");
  for (const SpawnAsk &a : g_spawn.asks) SET_MODEL_AS_NO_LONGER_NEEDED(a.model);
  g_spawn.placed.clear();
  g_spawn.asks.clear();
}

void SpawnMessage(const Message &m, double now) {
  SpawnAsk a;
  a.id = static_cast<int>(MsgNum(m, "id", 0));
  if (a.id <= 0) a.id = g_spawn.next;
  g_spawn.next = std::max(g_spawn.next, a.id + 1);
  std::string model = MsgStr(m, "model");
  a.model = model.rfind("0x", 0) == 0 ? static_cast<Hash>(std::strtoul(model.c_str(), nullptr, 16)) : GET_HASH_KEY(model.c_str());
  a.at = {static_cast<float>(MsgNum(m, "x", NAN)), 0, static_cast<float>(MsgNum(m, "y", NAN)), 0, static_cast<float>(MsgNum(m, "z", NAN)), 0};
  a.heading = static_cast<float>(MsgNum(m, "heading", 0));
  a.frozen = MsgBool(m, "frozen"), a.hazards = MsgBool(m, "hazards"), a.engineOff = MsgBool(m, "engineOff");
  a.t = now;
  if (!std::isfinite(a.at.x) || !std::isfinite(a.at.y) || !std::isfinite(a.at.z)) return SpawnFail(a.id, "no place");
  if (model.empty() || !IS_MODEL_IN_CDIMAGE(a.model)) return SpawnFail(a.id, "no model " + model);
  if (g_spawn.placed.size() + g_spawn.asks.size() >= SPAWN_MAX) return SpawnFail(a.id, "too many placed");
  for (const GatePlace &g : g_gates.list)
    if (std::hypot(g.x - a.at.x, g.y - a.at.y) < g.r + SPAWN_GATE_M && std::fabs(g.z - a.at.z) < 10.0f)
      return SpawnFail(a.id, "near gate " + std::to_string(g.id));
  REQUEST_MODEL(a.model);
  g_spawn.asks.push_back(a);
}

void StepSpawns(double now) {
  for (size_t k = 0; k < g_spawn.asks.size();) {
    SpawnAsk a = g_spawn.asks[k];
    if (!HAS_MODEL_LOADED(a.model)) {
      if (now - a.t > SPAWN_LOAD_S) {
        g_spawn.asks.erase(g_spawn.asks.begin() + static_cast<long>(k));
        SET_MODEL_AS_NO_LONGER_NEEDED(a.model);
        SpawnFail(a.id, "model didn't load");
      } else {
        k++;
      }
      continue;
    }
    g_spawn.asks.erase(g_spawn.asks.begin() + static_cast<long>(k));
    Placed p;
    p.id = a.id, p.model = a.model, p.vehicle = IS_MODEL_A_VEHICLE(a.model) != 0;
    if (p.vehicle) {
      Vehicle v = CREATE_VEHICLE(a.model, a.at.x, a.at.y, a.at.z + 0.5f, a.heading, FALSE, FALSE, FALSE);
      if (v) {
        SET_ENTITY_AS_MISSION_ENTITY(v, TRUE, TRUE);
        SET_VEHICLE_ON_GROUND_PROPERLY(v, 5.0f);
        SET_VEHICLE_HAS_BEEN_OWNED_BY_PLAYER(v, FALSE);
        SET_VEHICLE_DOORS_LOCKED(v, 2);
        SET_VEHICLE_ENGINE_ON(v, !a.engineOff, TRUE, a.engineOff);
        SET_VEHICLE_HANDBRAKE(v, TRUE);
        SET_VEHICLE_INDICATOR_LIGHTS(v, 0, a.hazards);
        SET_VEHICLE_INDICATOR_LIGHTS(v, 1, a.hazards);
      }
      p.e = v;
    } else {
      Entity o = CREATE_OBJECT(a.model, a.at.x, a.at.y, a.at.z + 0.2f, FALSE, FALSE, TRUE);
      if (o) {
        SET_ENTITY_AS_MISSION_ENTITY(o, TRUE, TRUE);
        SET_ENTITY_HEADING(o, a.heading);
        PLACE_OBJECT_ON_GROUND_PROPERLY(o);
      }
      p.e = o;
    }
    SET_MODEL_AS_NO_LONGER_NEEDED(a.model);
    if (!p.e) {
      SpawnFail(a.id, "creation failed");
      continue;
    }
    if (a.frozen) FREEZE_ENTITY_POSITION(p.e, TRUE);
    g_spawn.placed.push_back(p);
    Log("spawn " + std::to_string(a.id) + ": " + HashKey(a.model) + (p.vehicle ? " vehicle" : " prop") + " at " + Vec(a.at) + " heading " + Num(a.heading) +
        (a.frozen ? ", frozen" : "") + (a.hazards ? ", hazards" : "") + (a.engineOff ? ", engine off" : ""));
  }
}

std::string SpawnState() {
  std::erase_if(g_spawn.placed, [](const Placed &p) { return !DOES_ENTITY_EXIST(p.e); });  // a story reload clears the world
  std::string list, failed;
  char buf[160];
  for (const Placed &p : g_spawn.placed) {
    Vector3 q = GET_ENTITY_COORDS(p.e, FALSE);
    snprintf(buf, sizeof(buf), "%s[%d,\"0x%08X\",%d,%.2f,%.2f,%.2f,%.1f]", list.empty() ? "" : ",", p.id, p.model, p.vehicle ? 1 : 0, q.x, q.y, q.z, GET_ENTITY_HEADING(p.e));
    list += buf;
  }
  for (const auto &[id, why] : g_spawn.failed) {
    std::string w = why;
    std::erase(w, '"');
    failed += (failed.empty() ? "[" : ",[") + std::to_string(id) + ",\"" + w + "\"]";
  }
  return "\"spawned\":{\"next\":" + std::to_string(g_spawn.next) + ",\"asks\":" + std::to_string(g_spawn.asks.size()) + ",\"p\":[" + list + "],\"f\":[" + failed + "]}";
}

// deletes cars of a model near the player's, other than the player's own: test leads left behind (never what spawn placed)
void ClearModel(Hash model, float radius) {
  if (!g_veh.handle) return;
  Vector3 p = GET_ENTITY_COORDS(g_veh.handle, TRUE);
  for (int i = 0; i < 100; i++) {
    Vehicle v = GET_CLOSEST_VEHICLE(p.x, p.y, p.z, radius, model, 70);
    if (!v || v == g_veh.handle || IsPlaced(v)) break;
    SET_ENTITY_AS_MISSION_ENTITY(v, TRUE, TRUE);
    DELETE_VEHICLE(&v);
  }
}

// scenario points that put drivers and working trucks on the road (the parked, empty and broken-down ones stay on)
const char *const DRIVEN_SCENARIOS[] = {
    "WORLD_VEHICLE_AMBULANCE", "WORLD_VEHICLE_BICYCLE_BMX", "WORLD_VEHICLE_BICYCLE_BMX_BALLAS", "WORLD_VEHICLE_BICYCLE_BMX_FAMILY",
    "WORLD_VEHICLE_BICYCLE_BMX_HARMONY", "WORLD_VEHICLE_BICYCLE_BMX_VAGOS", "WORLD_VEHICLE_BICYCLE_MOUNTAIN", "WORLD_VEHICLE_BICYCLE_ROAD",
    "WORLD_VEHICLE_BIKE_OFF_ROAD_RACE", "WORLD_VEHICLE_BIKER", "WORLD_VEHICLE_BOAT_IDLE", "WORLD_VEHICLE_BOAT_IDLE_ALAMO",
    "WORLD_VEHICLE_BOAT_IDLE_MARQUIS", "WORLD_VEHICLE_BUSINESSMEN", "WORLD_VEHICLE_HELI_LIFEGUARD", "WORLD_VEHICLE_CONSTRUCTION_SOLO",
    "WORLD_VEHICLE_CONSTRUCTION_PASSENGERS", "WORLD_VEHICLE_DRIVE_PASSENGERS", "WORLD_VEHICLE_DRIVE_PASSENGERS_LIMITED",
    "WORLD_VEHICLE_DRIVE_SOLO", "WORLD_VEHICLE_FARM_WORKER", "WORLD_VEHICLE_FIRE_TRUCK", "WORLD_VEHICLE_MILITARY_PLANES_BIG",
    "WORLD_VEHICLE_MILITARY_PLANES_SMALL", "WORLD_VEHICLE_PASSENGER_EXIT", "WORLD_VEHICLE_POLICE_BIKE", "WORLD_VEHICLE_POLICE_CAR",
    "WORLD_VEHICLE_POLICE_NEXT_TO_CAR", "WORLD_VEHICLE_QUARRY", "WORLD_VEHICLE_SALTON", "WORLD_VEHICLE_SALTON_DIRT_BIKE",
    "WORLD_VEHICLE_SECURITY_CAR", "WORLD_VEHICLE_STREETRACE", "WORLD_VEHICLE_TOURBUS", "WORLD_VEHICLE_TOURIST", "WORLD_VEHICLE_TANDL",
    "WORLD_VEHICLE_TRACTOR", "WORLD_VEHICLE_TRACTOR_BEACH", "WORLD_VEHICLE_TRUCK_LOGS", "WORLD_VEHICLE_TRUCKS_TRAILERS"};

// the game's sources of traffic that the density multipliers leave going, held until set again; off also stops new
// parked cars from the generators
void TrafficSources(bool on) {
  SET_ALL_VEHICLE_GENERATORS_ACTIVE_IN_AREA(-10000.0f, -10000.0f, -1000.0f, 10000.0f, 10000.0f, 2000.0f, on, TRUE);
  if (on) SET_ALL_VEHICLE_GENERATORS_ACTIVE();
  SET_ALL_LOW_PRIORITY_VEHICLE_GENERATORS_ACTIVE(on);
  if (on) RESET_SCENARIO_TYPES_ENABLED();
  else
    for (const char *s : DRIVEN_SCENARIOS) SET_SCENARIO_TYPE_ENABLED(s, FALSE);
  SET_GARBAGE_TRUCKS(on);
  SET_RANDOM_BOATS(on);
  SET_RANDOM_TRAINS(on);
  if (!on) DELETE_ALL_TRAINS();
  SET_CREATE_RANDOM_COPS(on);
  SET_CREATE_RANDOM_COPS_NOT_ON_SCENARIOS(on);
  SET_CREATE_RANDOM_COPS_ON_SCENARIOS(on);
  SET_VEHICLE_POPULATION_BUDGET(on ? 3 : 0);
}

// m: with traffic off, vehicles still turning up are deleted within CULL_RADIUS, but one on screen only past CULL_NEAR,
// so none vanishes right in front of the camera
constexpr float CULL_RADIUS = 500.0f, CULL_NEAR = 30.0f;
constexpr double CULL_EVERY = 2.0;  // s

// deletes the game's own moving or driven vehicles (and who's in them) around the car, anywhere or as CULL_NEAR allows;
// parked cars, the player's, script-made ones (our test lead) and trains stay. Returns how many went.
int CullTraffic(bool anywhere) {
  if (!g_veh.handle) return 0;
  static VehicleHandles handles;
  int count = AllVehicles(handles), culled = 0;
  Vector3 p = GET_ENTITY_COORDS(g_veh.handle, TRUE);
  for (int i = 0; i < count; i++) {
    Vehicle v = handles[i];
    if (v == g_veh.handle || v == g_lead.veh || !DOES_ENTITY_EXIST(v)) continue;
    int population = GET_ENTITY_POPULATION_TYPE(v);
    if (population < 1 || population > 5 || IS_THIS_MODEL_A_TRAIN(GET_ENTITY_MODEL(v))) continue;
    Vector3 q = GET_ENTITY_COORDS(v, TRUE);
    float d2 = (q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y);
    if (d2 > CULL_RADIUS * CULL_RADIUS) continue;
    Ped occupants[16];
    int n = 0;
    bool driven = false, player = false;
    for (int seat = -1; seat < GET_VEHICLE_MAX_NUMBER_OF_PASSENGERS(v) && n < static_cast<int>(std::size(occupants)); seat++) {
      Ped o = GET_PED_IN_VEHICLE_SEAT(v, seat, FALSE);
      if (!o || !DOES_ENTITY_EXIST(o)) continue;
      player |= IS_PED_A_PLAYER(o) != 0;
      driven |= seat == -1 && !IS_PED_DEAD_OR_DYING(o, TRUE);
      occupants[n++] = o;
    }
    if (player || (!driven && GET_ENTITY_SPEED(v) < 1.0f)) continue;
    if (!anywhere && d2 < CULL_NEAR * CULL_NEAR && IS_ENTITY_ON_SCREEN(v)) continue;
    for (int k = 0; k < n; k++) {
      SET_ENTITY_AS_MISSION_ENTITY(occupants[k], TRUE, TRUE);
      DELETE_PED(&occupants[k]);
    }
    SET_ENTITY_AS_MISSION_ENTITY(v, TRUE, TRUE);
    DELETE_VEHICLE(&v);
    culled++;
  }
  return culled;
}

void StepLead(double now) {
  Lead &l = g_lead;
  if (!l.loading || !g_veh.handle) return;
  if (!HAS_MODEL_LOADED(l.model)) {
    if (now - l.t > 10) {
      Log("lead: model didn't load");
      l.loading = false;
    }
    return;
  }
  l.loading = false;
  Vector3 mn{}, mx{};
  GET_MODEL_DIMENSIONS(l.model, &mn, &mx);
  l.rearY = mn.y;
  // its rear about the given distance ahead of the camera, moved onto the road there at the player's offset from the
  // road's nodes, so it's in the same lane where the road curves (the state reports its true range)
  float heading = GET_ENTITY_HEADING(g_veh.handle);
  Vector3 p = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(g_veh.handle, 0.0f, g_veh.mountY + l.dist - mn.y, 0.0f);
  Vector3 egoPos = GET_ENTITY_COORDS(g_veh.handle, TRUE), egoNode{}, node{};
  float egoNodeHeading = 0, nodeHeading = 0;
  if (GET_CLOSEST_VEHICLE_NODE_WITH_HEADING(egoPos.x, egoPos.y, egoPos.z, &egoNode, &egoNodeHeading, 1, 3.0f, 0.0f) &&
      GET_CLOSEST_VEHICLE_NODE_WITH_HEADING(p.x, p.y, p.z, &node, &nodeHeading, 1, 3.0f, 0.0f)) {
    auto aligned = [heading](float h) { return std::fabs(std::remainder(h - heading, 360.0f)) > 90.0f ? h + 180.0f : h; };
    egoNodeHeading = aligned(egoNodeHeading) * DEG;
    nodeHeading = aligned(nodeHeading) * DEG;
    // headings are counterclockwise from north: right is (cos h, sin h)
    float offset = (egoPos.x - egoNode.x) * std::cos(egoNodeHeading) + (egoPos.y - egoNode.y) * std::sin(egoNodeHeading);
    p = node;
    p.x += offset * std::cos(nodeHeading);
    p.y += offset * std::sin(nodeHeading);
    heading = nodeHeading / DEG;
  }
  l.veh = CREATE_VEHICLE(l.model, p.x, p.y, p.z + 0.5f, heading, FALSE, FALSE, FALSE);
  SET_MODEL_AS_NO_LONGER_NEEDED(l.model);
  if (!l.veh) {
    Log("lead: vehicle creation failed");
    return;
  }
  SET_ENTITY_AS_MISSION_ENTITY(l.veh, TRUE, TRUE);
  SET_VEHICLE_ON_GROUND_PROPERLY(l.veh, 5.0f);
  if (l.speed > 0) {
    l.driver = CREATE_RANDOM_PED_AS_DRIVER(l.veh, TRUE);
    SET_BLOCKING_OF_NON_TEMPORARY_EVENTS(l.driver, TRUE);
    SET_VEHICLE_ENGINE_ON(l.veh, TRUE, TRUE, FALSE);
    SET_VEHICLE_FORWARD_SPEED(l.veh, l.speed);
    TASK_VEHICLE_DRIVE_WANDER(l.driver, l.veh, l.speed, 786603);  // normal driving: keeps to lanes, stops at lights
    SET_VEHICLE_MAX_SPEED(l.veh, l.speed);  // the task alone drives well over its speed
  } else {
    SET_VEHICLE_HANDBRAKE(l.veh, TRUE);
  }
  Log("lead: placed " + Num(l.dist) + " m ahead, speed " + Num(l.speed));
}

// the test lead's rear relative to the camera: ahead, left, and its speed along the ego car's heading
bool LeadTruth(float &ahead, float &left, float &speed) {
  if (!g_lead.veh || !DOES_ENTITY_EXIST(g_lead.veh) || !g_veh.handle) return false;
  Vector3 rear = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(g_lead.veh, 0.0f, g_lead.rearY, 0.0f);
  Vector3 rel = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(g_veh.handle, rear.x, rear.y, rear.z);
  ahead = rel.y - g_veh.mountY;
  left = -(rel.x - g_veh.mountX);
  float dh = (GET_ENTITY_HEADING(g_lead.veh) - GET_ENTITY_HEADING(g_veh.handle)) * DEG;
  speed = GET_ENTITY_SPEED_VECTOR(g_lead.veh, TRUE).y * std::cos(dh);
  return true;
}

// the range from the camera to the first vehicle straight ahead, within 100 m (0 for none): a check on openpilot's
// lead in ordinary traffic, where the road is straight
float VehicleAhead(double now) {
  static float range = 0;
  static double next = 0;
  if (now < next || !g_veh.handle) return range;
  next = now + 0.1;
  Vector3 a = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(g_veh.handle, g_veh.mountX, g_veh.mountY + 0.5f, g_veh.mountZ - 0.5f);
  Vector3 b = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(g_veh.handle, g_veh.mountX, g_veh.mountY + 100.0f, g_veh.mountZ - 0.5f);
  int test = START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE(a.x, a.y, a.z, b.x, b.y, b.z, 2, g_veh.handle, 7);
  BOOL hit = FALSE;
  Vector3 end{}, normal{};
  Entity e = 0;
  range = 0;
  if (GET_SHAPE_TEST_RESULT(test, &hit, &end, &normal, &e) == 2 && hit) {
    Vector3 rel = GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(g_veh.handle, end.x, end.y, end.z);
    range = rel.y - g_veh.mountY;
  }
  return range;
}

// the camera's height above the ground under it
float CameraHeight(double now) {
  static float height = 0;
  static double next = 0;
  if (now < next || !g_veh.handle) return height;
  next = now + 0.5;
  Vector3 c = GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(g_veh.handle, g_veh.mountX, g_veh.mountY, g_veh.mountZ);
  float ground = 0;
  if (GET_GROUND_Z_FOR_3D_COORD(c.x, c.y, c.z, &ground, FALSE, FALSE)) height = c.z - ground;
  return height;
}

// *** AI driver ***

void AiOn(Ped ped) {
  g_ai.on = true;
  g_aiOn = true;
  g_ai.hasTarget = g_ai.tasked = false;
  g_ai.error.clear();
  g_aiAbortPresses = 0;
  // openpilot's last command lets go: the handbrake it may hold, and its outputs in the state
  if (g_ctl.wasLive) ReleaseControls();
  g_ctl.wasLive = false;
  g_ctl.steerOut = g_ctl.throttleOut = g_ctl.brakeOut = 0;
  SET_BLOCKING_OF_NON_TEMPORARY_EVENTS(ped, TRUE);
  Log("ai on: " + g_ai.task + ", speed " + Num(g_ai.speed) + ", style " + std::to_string(g_ai.style) + ", ability " + Num(g_ai.ability) +
      ", aggressiveness " + Num(g_ai.aggressiveness));
}

void AiOff(Ped ped, const std::string &why) {
  if (!g_ai.on) return;
  if (g_ai.tasked) CLEAR_PED_TASKS(ped);  // leaves a driver in its seat, unlike the _IMMEDIATELY version
  SET_PED_KEEP_TASK(ped, FALSE);
  SET_BLOCKING_OF_NON_TEMPORARY_EVENTS(ped, FALSE);
  g_ai.on = g_ai.tasked = false;
  g_aiOn = false;
  g_ai.status = 7;
  g_ai.mode.clear();
  Log("ai off (" + why + ")");
}

float Dist2d(const Vector3 &a, const Vector3 &b) { return std::hypot(a.x - b.x, a.y - b.y); }

void StepAi(Ped ped, Vehicle v, double now) {
  if (g_aiAbortPresses.exchange(0) && g_ai.on) {
    g_ai.aborts++;
    AiOff(ped, "engage key");
  }
  if (!g_ai.on) return;
  if (!v || GET_PED_IN_VEHICLE_SEAT(v, -1, FALSE) != ped) {
    g_ai.error = v ? "not the driver" : "not in a vehicle";
    AiOff(ped, g_ai.error);
    return;
  }
  for (int input : {INPUT_VEH_MOVE_LR, INPUT_VEH_ACCELERATE, INPUT_VEH_BRAKE, INPUT_VEH_HANDBRAKE, INPUT_VEH_EXIT})
    DISABLE_CONTROL_ACTION(0, input, TRUE);
  // the task's own indicators come and go; the bridge's stay on, so the frames match its desire labels
  SET_VEHICLE_INDICATOR_LIGHTS(v, 1, g_indicator == 1);
  SET_VEHICLE_INDICATOR_LIGHTS(v, 0, g_indicator == 2);

  Vector3 w{};
  bool hasWaypoint = WaypointAt(w);
  bool wander = g_ai.task == "wander" || (!g_ai.hasTarget && !hasWaypoint);
  g_ai.mode = wander ? "wander" : g_ai.hasTarget ? "target" : "waypoint";
  Vector3 target = g_ai.target;
  if (g_ai.mode == "waypoint") {
    if (now - g_ai.waypointAt > 1.0) {
      // the road node nearest the waypoint, whose blip has no height
      Vector3 node{};
      float heading = 0;
      g_ai.waypoint = GET_CLOSEST_VEHICLE_NODE_WITH_HEADING(w.x, w.y, w.z, &node, &heading, 1, 3.0f, 0.0f) ? node : w;
      g_ai.waypointAt = now;
    }
    target = g_ai.waypoint;
  }
  std::string task = wander ? "wander" : g_ai.task == "coord" ? "coord" : "longrange";
  static const Hash taskHashes[3] = {GET_HASH_KEY("SCRIPT_TASK_VEHICLE_DRIVE_WANDER"), GET_HASH_KEY("SCRIPT_TASK_VEHICLE_DRIVE_TO_COORD"),
                                     GET_HASH_KEY("SCRIPT_TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE")};
  Hash hash = taskHashes[task == "wander" ? 0 : task == "coord" ? 1 : 2];
  g_ai.status = g_ai.tasked ? GET_SCRIPT_TASK_STATUS(ped, hash) : 7;

  std::string key = task + ":" + g_ai.mode;
  bool changed = key != g_ai.taskedKey || (!wander && Dist2d(target, g_ai.taskedTarget) + std::fabs(target.z - g_ai.taskedTarget.z) > 1.0f);
  // a finished task arrived or gave up: again, now and then, unless it's there
  bool retry = g_ai.tasked && g_ai.status == 7 && now - g_ai.taskedAt > 2.0 && (wander || Dist2d(g_m.pos, target) > g_ai.stopRange + 5.0f);
  if (!g_ai.tasked || (changed && (key != g_ai.taskedKey || now - g_ai.taskedAt > 0.5)) || retry) {
    SET_DRIVER_ABILITY(ped, g_ai.ability);
    SET_DRIVER_AGGRESSIVENESS(ped, g_ai.aggressiveness);
    if (task == "wander") TASK_VEHICLE_DRIVE_WANDER(ped, v, g_ai.speed, g_ai.style);
    else if (task == "coord")
      TASK_VEHICLE_DRIVE_TO_COORD(ped, v, target.x, target.y, target.z, g_ai.speed, 0, GET_ENTITY_MODEL(v), g_ai.style, g_ai.stopRange, g_ai.straightLine);
    else TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE(ped, v, target.x, target.y, target.z, g_ai.speed, g_ai.style, g_ai.stopRange);
    SET_PED_KEEP_TASK(ped, TRUE);
    if (!g_ai.tasked || retry || key != g_ai.taskedKey)
      Log("ai: " + key + " to " + Vec(target) + (retry ? " (again)" : ""));
    g_ai.tasked = true;
    g_ai.taskedKey = key;
    g_ai.taskedTarget = target;
    g_ai.taskedAt = now;
    g_ai.retasks++;
    g_ai.speedPending = true;  // once the task runs: it may not take them before
    g_ai.status = 0;
  }
  if (g_ai.status == 1 && (g_ai.speedPending || g_ai.stylePending)) {
    SET_DRIVE_TASK_CRUISE_SPEED(ped, g_ai.speed);
    SET_DRIVE_TASK_MAX_CRUISE_SPEED(ped, g_ai.speed, TRUE);
    if (g_ai.stylePending) SET_DRIVE_TASK_DRIVING_STYLE(ped, g_ai.style);
    g_ai.speedPending = g_ai.stylePending = false;
  }
}

// "ai":{on, mode, task, status (the game's: 0 starting, 1 running, 7 finished), target, speed, style, retasks, aborts (the
// engage key), stoppedAtLight, error}
std::string AiState(Vehicle v) {
  std::string s = "\"ai\":{\"on\":" + std::string(g_ai.on ? "true" : "false");
  if (g_ai.on) {
    s += ",\"mode\":\"" + g_ai.mode + "\",\"task\":\"" + g_ai.task + "\",\"status\":" + std::to_string(g_ai.status) + ",\"speed\":" + Num(g_ai.speed) +
         ",\"style\":" + std::to_string(g_ai.style) + ",\"retasks\":" + std::to_string(g_ai.retasks) +
         ",\"stoppedAtLight\":" + (IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS(v) ? "true" : "false");
    if (g_ai.tasked && g_ai.mode != "wander") s += ",\"target\":" + Vec(g_ai.taskedTarget);
  }
  s += ",\"aborts\":" + std::to_string(g_ai.aborts);
  if (!g_ai.error.empty()) s += ",\"error\":\"" + g_ai.error + "\"";
  return s + "}";
}

void HandleMessage(const Message &m, double now) {
  std::string type = MsgStr(m, "type");
  if (type == "connected") {
    g_framesCmd = -1, g_connectedAt = now;
  } else if (type == "frames") {
    g_framesCmd = MsgBool(m, "on") ? 1 : 0;
  } else if (type == "control") {
    g_ctl.active = MsgBool(m, "active");
    g_ctl.curvature = static_cast<float>(MsgNum(m, "curvature"));
    g_ctl.accel = static_cast<float>(MsgNum(m, "accel"));
    g_ctl.reverse = std::clamp(static_cast<float>(MsgNum(m, "reverse", 0.0)), 0.0f, 3.0f);
    g_ctl.t = now;
  } else if (type == "hud") {
    g_hud.setKph = static_cast<float>(MsgNum(m, "setSpeed"));
    g_hud.limitKph = static_cast<float>(MsgNum(m, "limit", 0.0));
    g_hud.metric = MsgBool(m, "metric");
    g_hud.engaged = MsgBool(m, "engaged");
    auto line = [&](const char *key) {
      std::string text = MsgStr(m, key).substr(0, 48);
      std::erase(text, '~');
      return text;
    };
    g_hud.action = line("action");
    g_hud.activity = line("activity");
    g_hud.rules = line("rules");
    g_hud.traffic = line("traffic");
    g_hud.t = now;
  } else if (type == "event") {
    // {"type": "event", "sound": a name, "text": ..., "secs": s}, either left out
    PlayEventSound(MsgStr(m, "sound"));
    std::string text = MsgStr(m, "text").substr(0, 90);
    std::erase(text, '~');  // GTA's text formatting
    if (!text.empty()) g_event = {text, now + std::clamp(MsgNum(m, "secs", 4.0), 0.5, 30.0)};
  } else if (type == "engaged") {
    g_engaged = MsgBool(m, "on");
  } else if (type == "indicatorOff") {
    SetIndicator(0);
  } else if (type == "setIndicator") {
    std::string side = MsgStr(m, "side");
    SetIndicator(side == "left" ? 1 : side == "right" ? 2 : 0);
  } else if (type == "ind") {
    // {"type": "ind", "side": "left"|"right"|"none"}: the indicator arrows on the player's screen (DrawIndArrows)
    std::string side = MsgStr(m, "side");
    int s = side == "left" ? 1 : side == "right" ? 2 : 0;
    if (s != g_indArrows.side) g_indArrows.side = s, g_indArrows.since = now;
    g_indArrows.t = now;
  } else if (type == "lamps") {
    // {"type": "lamps", "on": 0|1}: the lamps' colour fix (LampsStep) off, every lamp then the game's own again, or on
    bool on = MsgBool(m, "on", true);
    if (on != g_lamps.on) {
      if (!on)
        for (Lamp &l : g_lamps.list) LampOverride(l, -1);
      g_lamps.on = on;
      g_lamps.seq = -1;
      Log(std::string("lamps: ") + (on ? "on" : "off"));
    }
  } else if (type == "camera") {
    g_camPitch = static_cast<float>(MsgNum(m, "pitch", g_camPitch));
    g_camYaw = static_cast<float>(MsgNum(m, "yaw", g_camYaw));
    // mount position for this car, meters: forward of the vehicle origin, and up from the ground
    if (m.count("forward") && g_veh.handle) {
      g_veh.baseY = static_cast<float>(MsgNum(m, "forward"));
      WritePrivateProfileStringA("mount_forward", ModelKey(g_veh.handle).c_str(), Num(g_veh.baseY).c_str(), IniPath().c_str());
    }
    if (m.count("height")) {
      float height = static_cast<float>(MsgNum(m, "height"));
      g_veh.baseZ += height - g_cfg.mountHeight;
      g_cfg.mountHeight = height;
    }
    ApplyMount();
    Log("camera: forward " + Num(g_veh.mountY) + ", up " + Num(g_veh.mountZ) + ", pitch " + Num(g_camPitch) + ", yaw " + Num(g_camYaw));
    if (g_cam) AttachCamera();
  } else if (type == "mount") {
    // where the camera goes on each car: mode=comma|dashcam; drop, back (m, dashcam: below the roof, behind the glass);
    // the jitter added to it: dx, dy, dz (m right, forward, up), pitch, yaw (deg); jitter=0 clears it
    std::string mode = MsgStr(m, "mode", g_mount.mode);
    if (mode == "comma" || mode == "dashcam") g_mount.mode = mode;
    g_mount.drop = std::clamp(static_cast<float>(MsgNum(m, "drop", g_mount.drop)), 0.0f, 0.5f);
    g_mount.back = std::clamp(static_cast<float>(MsgNum(m, "back", g_mount.back)), 0.0f, 0.5f);
    if (m.count("jitter") && !MsgBool(m, "jitter")) g_mount.dx = g_mount.dy = g_mount.dz = g_mount.pitch = g_mount.yaw = 0;
    g_mount.dx = std::clamp(static_cast<float>(MsgNum(m, "dx", g_mount.dx)), -0.2f, 0.2f);
    g_mount.dy = std::clamp(static_cast<float>(MsgNum(m, "dy", g_mount.dy)), -0.2f, 0.2f);
    g_mount.dz = std::clamp(static_cast<float>(MsgNum(m, "dz", g_mount.dz)), -0.2f, 0.2f);
    g_mount.pitch = std::clamp(static_cast<float>(MsgNum(m, "pitch", g_mount.pitch)), -10.0f, 10.0f);
    g_mount.yaw = std::clamp(static_cast<float>(MsgNum(m, "yaw", g_mount.yaw)), -10.0f, 10.0f);
    if (g_veh.handle) {
      CommaMount();
      ApplyMount();
      g_veh.dashcamAt = g_mount.mode == "dashcam" ? now : 0;
    }
    Log("mount " + g_mount.mode + ", drop " + Num(g_mount.drop) + ", back " + Num(g_mount.back) + ", jitter " + Num(g_mount.dx) + "," +
        Num(g_mount.dy) + "," + Num(g_mount.dz) + " m, " + Num(g_mount.pitch) + "," + Num(g_mount.yaw) + " deg");
  } else if (type == "vehicle") {
    // model= (a name, or a hash as 0x...) replaces the player's car with a new one of it, where it is and at its speed,
    // unless it's that model already (force=1 replaces it anyway); primary, secondary, pearl, wheel (palette indices) and
    // dirt (0-15) colour the new car, or with no model the current one
    Colours c;
    c.primary = static_cast<int>(MsgNum(m, "primary", -1));
    c.secondary = static_cast<int>(MsgNum(m, "secondary", -1));
    c.pearl = static_cast<int>(MsgNum(m, "pearl", -1));
    c.wheel = static_cast<int>(MsgNum(m, "wheel", -1));
    c.dirt = static_cast<float>(MsgNum(m, "dirt", -1));
    std::string model = MsgStr(m, "model");
    Hash hash = model.empty() ? 0 : model.rfind("0x", 0) == 0 ? static_cast<Hash>(std::strtoul(model.c_str(), nullptr, 16)) : GET_HASH_KEY(model.c_str());
    if (!hash || (g_veh.handle && hash == g_veh.model && !MsgBool(m, "force"))) {
      if (g_veh.handle) ApplyColours(g_veh.handle, c);
      g_swap.error.clear();
    } else if (!IS_MODEL_IN_CDIMAGE(hash) || !IS_MODEL_A_VEHICLE(hash)) {
      g_swap.error = "no vehicle model " + HashKey(hash);
      Log("vehicle: " + g_swap.error);
    } else {
      REQUEST_MODEL(hash);
      g_swap.step = 1;
      g_swap.model = hash;
      g_swap.colours = c;
      g_swap.t = now;
    }
  } else if (type == "interleave") {
    g_cfg.interleave = MsgBool(m, "on", g_cfg.interleave);
    g_cfg.interleaveLag = std::clamp(static_cast<int>(MsgNum(m, "lag", g_cfg.interleaveLag)), 0, 8);
    g_cfg.presentHook = MsgBool(m, "hook", g_cfg.presentHook);
    g_cfg.splitViews = MsgBool(m, "split", g_cfg.splitViews);
    g_cfg.wideDelay = static_cast<float>(MsgNum(m, "wide_delay", g_cfg.wideDelay));
    g_cfg.tickHz = std::clamp(static_cast<float>(MsgNum(m, "tick_hz", g_cfg.tickHz)), 0.0f, 240.0f);
    Log("interleave " + std::string(g_cfg.interleave ? "on" : "off") + ", lag " + std::to_string(g_cfg.interleaveLag) +
        (g_cfg.splitViews ? ", split views" : "") + (g_cfg.tickHz > 0 ? ", " + Num(g_cfg.tickHz) + " frames a second" : std::string()));
  } else if (type == "debug") {
    // the map debug overlay: on, layers (gta5_overlay.py's letters), force (also while recording), ground (on the
    // game's ground), lift (m above the road)
    g_debug.on = MsgBool(m, "on", g_debug.on);
    std::string layers = MsgStr(m, "layers");
    if (!layers.empty()) g_debug.layers = g_debug.fullLayers = layers;
    g_debug.level = g_debug.on ? 3 : 0;
    if (m.count("level")) DebugLevel(std::clamp(static_cast<int>(MsgNum(m, "level", 3)), 0, 4));
    else if (g_debug.on && g_debug.kept >= 0) DebugLevel(g_debug.kept);  // the key's last choice, not every layer
    g_debug.force = MsgBool(m, "force", g_debug.force);
    g_debug.ground = MsgBool(m, "ground", g_debug.ground);
    g_debug.thin = MsgBool(m, "thin", g_debug.thin);
    g_debug.casing = MsgBool(m, "casing", g_debug.casing);
    g_debug.lift = std::clamp(static_cast<float>(MsgNum(m, "lift", g_debug.lift)), -1.0f, 3.0f);
    g_debug.width = std::clamp(static_cast<float>(MsgNum(m, "width", g_debug.width)), 0.1f, 20.0f);
    g_debug.alpha = std::clamp(static_cast<float>(MsgNum(m, "alpha", g_debug.alpha)), 0.05f, 1.0f);
    g_debug.dist = std::clamp(static_cast<float>(MsgNum(m, "dist", g_debug.dist)), 5.0f, 1000.0f);
    g_debug.grow = std::clamp(static_cast<float>(MsgNum(m, "grow", g_debug.grow)), 0.0f, 1000.0f);
    g_debug.sides = MsgNum(m, "sides", g_debug.sides) >= 2 ? 2 : 1;
    g_debug.flip = MsgBool(m, "flip", g_debug.flip);
    g_debug.maxPolys = std::clamp(static_cast<int>(MsgNum(m, "max", g_debug.maxPolys)), 0, 200000);
    g_debug.probes = std::clamp(static_cast<int>(MsgNum(m, "probes", g_debug.probes)), 0, 10000);
    if (m.count("widths")) ParseLayerWidths(MsgStr(m, "widths"));
    if (m.count("legend")) g_debug.legend = MsgStr(m, "legend").substr(0, 600);
    if (!g_debug.on) g_debug.lines.clear(), g_debug.vertices = 0;
    Log("debug " + std::string(g_debug.on ? "on" : "off") + ", layers " + g_debug.layers + (g_debug.force ? ", forced" : "") +
        (g_debug.thin ? ", thin" : ", width " + Num(g_debug.width) + (g_debug.ground ? " on the ground" : " at the map's heights")) +
        ", to " + Num(g_debug.dist) + " m");
  } else if (type == "raydbg") {
    // g: "k:x,y,z;x,y,z|k:..." world metres; txt: a line of words
    g_rayDbg.marks.clear();
    std::stringstream segs(MsgStr(m, "g"));
    std::string seg, tok;
    while (std::getline(segs, seg, '|')) {
      if (seg.size() < 3 || seg[1] != ':') continue;
      std::vector<P3> pts;
      std::stringstream ss(seg.substr(2));
      while (std::getline(ss, tok, ';')) {
        float x, y, z;
        if (std::sscanf(tok.c_str(), "%f,%f,%f", &x, &y, &z) == 3 && pts.size() < 80) pts.push_back({x, y, z});
      }
      g_rayDbg.marks.emplace_back(seg[0], std::move(pts));
    }
    // ob: "x,y,z,c;..." each thing near the way, c its treatment (RAY_TREATS); left out by a driver from before the view
    g_rayDbg.obs.clear();
    std::stringstream obs(MsgStr(m, "ob"));
    while (std::getline(obs, tok, ';')) {
      float x, y, z;
      char c;
      if (std::sscanf(tok.c_str(), "%f,%f,%f,%c", &x, &y, &z, &c) == 4 && g_rayDbg.obs.size() < 60) g_rayDbg.obs.push_back({{x, y, z}, c});
    }
    g_rayDbg.txt = MsgStr(m, "txt").substr(0, 160);
    g_rayDbg.t = now;
  } else if (type == "plan") {
    // g: lines "k:x,y,z;x,y,z;...|k:..." in metres, k the kind (V when left out); empty: no plan
    g_plan.lines.clear(), g_plan.mapZ.clear();
    std::stringstream segs(MsgStr(m, "g"));
    std::string seg, tok;
    while (std::getline(segs, seg, '|')) {
      char kind = 'V';
      if (seg.size() > 2 && seg[1] == ':') kind = seg[0], seg = seg.substr(2);
      std::vector<P3> pts;
      std::stringstream ss(seg);
      while (std::getline(ss, tok, ';')) {
        float x, y, z;
        if (std::sscanf(tok.c_str(), "%f,%f,%f", &x, &y, &z) == 3) pts.push_back({x, y, z});
      }
      std::vector<float> sent;
      for (const P3 &p : pts) sent.push_back(p.z);
      // on the game's own ground: the map's heights are off from the road by varying amounts on some hills, where the
      // line popped in and out of the surface (the cache GroundStep keeps, so each place is probed once)
      for (P3 &p : pts) {
        float z;
        if (!GroundCached(p, now, z)) {
          if (!GET_GROUND_Z_FOR_3D_COORD(p.x, p.y, p.z + PROBE_ABOVE, &z, FALSE, FALSE)) z = NAN;
          g_ground.insert_or_assign(GroundKey(p), GroundHit{z, now});
        }
        if (OnGround(kind, p.z, z)) p.z = z;
      }
      if (pts.size() >= 2) g_plan.lines.emplace_back(kind, std::move(pts)), g_plan.mapZ.push_back(std::move(sent));
    }
    // way: "x,y,z;..." the line ahead for the rays (drive.py send_plan), on the game's ground as the plan's points
    g_plan.way.clear(), g_plan.wayZ.clear();
    std::stringstream ws(MsgStr(m, "way"));
    while (std::getline(ws, tok, ';')) {
      P3 p;
      if (std::sscanf(tok.c_str(), "%f,%f,%f", &p.x, &p.y, &p.z) != 3) continue;
      g_plan.wayZ.push_back(p.z);
      float z;
      if (!GroundCached(p, now, z)) {
        if (!GET_GROUND_Z_FOR_3D_COORD(p.x, p.y, p.z + PROBE_ABOVE, &z, FALSE, FALSE)) z = NAN;
        g_ground.insert_or_assign(GroundKey(p), GroundHit{z, now});
      }
      if (OnGround('V', p.z, z)) p.z = z;
      g_plan.way.push_back(p);
    }
    const double region = MsgNum(m, "lightRegion", -1), index = MsgNum(m, "lightIndex", -1);
    g_plan.selectedLight = region >= 0 && region < LIGHT_REGIONS && index >= 0 && index < 65536
        ? static_cast<uint32_t>(region) | static_cast<uint32_t>(index) << 16 : 0;
    g_plan.lightX = static_cast<float>(MsgNum(m, "lightX"));
    g_plan.lightY = static_cast<float>(MsgNum(m, "lightY"));
    g_plan.lightFilter = MsgBool(m, "lightFilter");
    g_plan.t = now;
  } else if (type == "debugGeo") {
    if (!g_debug.on) return;
    // u: numbers to the metre (10 unless given: decimetres)
    float step = 1.0f / static_cast<float>(std::clamp(MsgNum(m, "u", 10), 1.0, 1000.0));
    ParseDebugGeo(MsgStr(m, "g"), static_cast<float>(MsgNum(m, "ox")), static_cast<float>(MsgNum(m, "oy")), static_cast<float>(MsgNum(m, "oz")),
                  step, g_debug.ground && !g_debug.thin, g_debug.lines, g_debug.vertices);
    P3 at = DebugOrigin();
    SortByDistance(g_debug.lines, at.x, at.y);
    if (g_debug.ground && !g_debug.thin) GroundFromCache(g_debug, now);
    g_debug.recording = MsgBool(m, "rec");
    g_debug.t = now;
  } else if (type == "roadq") {
    // GTA's closest road to a point as GET_CLOSEST_ROAD gives it (map audit): its two nodes, lanes towards each, median
    Vector3 a{}, b{};
    int toA = 0, toB = 0;
    float median = 0;
    float x = static_cast<float>(MsgNum(m, "x")), y = static_cast<float>(MsgNum(m, "y")), z = static_cast<float>(MsgNum(m, "z"));
    BOOL ok = GET_CLOSEST_ROAD(x, y, z, static_cast<float>(MsgNum(m, "p3", 1.0)), static_cast<int>(MsgNum(m, "p4", 1)), &a, &b, &toA, &toB, &median, FALSE);
    Log("roadq " + Num(x) + "," + Num(y) + "," + Num(z) + ": " +
        (ok ? "a " + Num(a.x) + "," + Num(a.y) + "," + Num(a.z) + " b " + Num(b.x) + "," + Num(b.y) + "," + Num(b.z) + " lanes to a " +
                  std::to_string(toA) + " to b " + std::to_string(toB) + " median " + Num(median)
            : std::string("none")));
  } else if (type == "trace") {
    std::string path = MsgStr(m, "path");
    bool ok = g_hook == Hook::On && !path.empty() && present_hook::RequestTrace(path, static_cast<unsigned>(MsgNum(m, "state", 0xC0)));
    Log("trace " + path + (ok ? "" : ": not taken (no present hook, no grab source, or one pending)"));
  } else if (type == "grab") {
    // the player's frame on whatever camera is on, the gameplay camera too. "w": as a JPEG at most that wide ("q": its
    // quality) instead of a whole BMP; "wait": given up if no frame came within that many s; "quiet": no log when taken
    std::string path = MsgStr(m, "path");
    if (g_cfg.interleave && g_cfg.presentHook && g_hook == Hook::Off)
      g_hook = present_hook::Install(Log, [](const HookFrame &f) { g_capture.ProcessShared(f); }) ? Hook::On : Hook::Failed;
    // "hud": 0 hides the HUD and the plugin's text, "lines": 0 the map's lines, flags and pins, for the frame (StepShot)
    bool quiet = MsgBool(m, "quiet", false), hud = MsgBool(m, "hud", true), lines = MsgBool(m, "lines", true);
    int w = static_cast<int>(MsgNum(m, "w", 0)), q = static_cast<int>(MsgNum(m, "q", 80));
    bool ok = g_hook == Hook::On && !path.empty() && !g_shot.on;
    if (ok && (!hud || !lines))
      g_shot = Shot{true, !hud, !lines, false, 0, w, q, path, MsgNum(m, "wait", 1.0), 0, quiet};
    else
      ok = ok && present_hook::RequestGrab(path, w, q, MsgNum(m, "wait", 1.0), quiet);
    if (!ok || !quiet) Log("grab " + path + (ok ? "" : ": not taken (no present hook, or one pending)"));
  } else if (type == "ortho") {
    // orthographic renders (ortho.cpp): op=scan fov= tol= x= y= z= | dump addr= n= | watch addr= secs=; addr is hex, or exe+hex
    std::string op = MsgStr(m, "op"), a = MsgStr(m, "addr");
    uintptr_t addr = 0;
    bool exe = a.rfind("exe+", 0) == 0;
    addr = std::strtoull(a.c_str() + (exe ? 4 : 0), nullptr, 16);
    if (exe) addr += reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    if (op == "scan")
      ortho::Scan(static_cast<float>(MsgNum(m, "fov", g_top.fov)), static_cast<float>(MsgNum(m, "tol", 1e-3)), static_cast<float>(MsgNum(m, "x", g_top.x)),
                  static_cast<float>(MsgNum(m, "y", g_top.y)), static_cast<float>(MsgNum(m, "z", g_top.ground + g_top.height)), Log);
    else if (op == "dump" && addr)
      ortho::Dump(addr, static_cast<int>(MsgNum(m, "n", 16)), Log, MsgBool(m, "q", false));
    else if (op == "box")
      ortho::SetBox(MsgBool(m, "on", true), static_cast<float>(MsgNum(m, "fov", g_top.fov)), static_cast<float>(MsgNum(m, "w", 76.8)),
                    static_cast<float>(MsgNum(m, "h", 43.2)), static_cast<float>(MsgNum(m, "near", -500)), static_cast<float>(MsgNum(m, "far", 2000)),
                    MsgBool(m, "jitter", true), static_cast<float>(MsgNum(m, "clip", NAN)),
                    static_cast<float>(MsgNum(m, "clipdepth", 120)), Log);
    else if (op == "stats")
      Log("ortho stats " + ortho::Stats());
    else if (op == "ptrscan" && addr)
      ortho::PointerScan(addr, static_cast<int>(MsgNum(m, "before", 64)), Log);
    else if (op == "strscan")
      ortho::StringScan(MsgStr(m, "s"), Log);
    else if (op == "targets" && addr)
      ortho::ListTargets(addr, static_cast<int>(MsgNum(m, "before", 64)), static_cast<int>(MsgNum(m, "after", 64)), MsgBool(m, "any", false), Log);
    else if (op == "gbuffer")
      ortho::FindGBuffer(static_cast<unsigned>(MsgNum(m, "state", 0xC0)), MsgStr(m, "name", "GBUFFER_0"), Log);
    else if (op == "gtrace")
      present_hook::SetGrabTrace(MsgBool(m, "on", true)), Log(std::string("ortho grab trace ") + (MsgBool(m, "on", true) ? "on" : "off"));
    else if (op == "gsrc")
      // a render target object's ID3D12Resource (at +res, 0x48) as the grab source, in state (D3D12_RESOURCE_STATES) at present
      ortho::GrabSource(addr, static_cast<int>(MsgNum(m, "res", 0x48)), static_cast<unsigned>(MsgNum(m, "state", 0xC0)), Log);
    else if (op == "water") {
      // a water mask of a grid of cells for the capture planner: per cell (rows from y0 up, columns from x0 east), the
      // number of its 3x3 sample points (centre, corners, edge middles) over the game's water, 0-9; written as text
      double x0 = MsgNum(m, "x0"), y0 = MsgNum(m, "y0"), dx = MsgNum(m, "dx", 100), dy = MsgNum(m, "dy", 100);
      int nx = std::clamp(static_cast<int>(MsgNum(m, "nx", 10)), 1, 4000), ny = std::clamp(static_cast<int>(MsgNum(m, "ny", 10)), 1, 4000);
      std::string out;
      out.reserve(size_t(nx + 1) * ny);
      for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
          int wet = 0;
          for (int a = -1; a <= 1; a++)
            for (int b = -1; b <= 1; b++) {
              float h = 0;
              wet += GET_WATER_HEIGHT_NO_WAVES(static_cast<float>(x0 + (i + 0.5 + 0.5 * a) * dx), static_cast<float>(y0 + (j + 0.5 + 0.5 * b) * dy), 1000.0f, &h) != 0;
            }
          out += static_cast<char>('0' + wet);
        }
        out += '\n';
      }
      std::string path = MsgStr(m, "path");
      FILE *f = nullptr;
      if (!path.empty() && !fopen_s(&f, path.c_str(), "wb") && f) fwrite(out.data(), 1, out.size(), f), fclose(f);
      Log("ortho water: " + std::to_string(nx) + "x" + std::to_string(ny) + " cells to " + path);
    } else if (op == "image")
      ortho::DumpImage(MsgStr(m, "path"), Log);
    else if (op == "watch" && addr)
      ortho::Watch(addr, static_cast<float>(MsgNum(m, "secs", 2)), Log);
    else
      Log("ortho: unknown op " + op);
  } else if (type == "park") {
    // for captures far from where the player is: the car (and the player in it) held still, hidden and without
    // collision at x, y, z, so the game streams the world, its collision too, around there; on=0 gives them back
    Ped ped = PLAYER_PED_ID();
    Entity e = g_veh.handle ? static_cast<Entity>(g_veh.handle) : static_cast<Entity>(ped);
    bool on = MsgBool(m, "on", true);
    g_parked = on;
    if (on) {
      FREEZE_ENTITY_POSITION(e, TRUE);
      SET_ENTITY_COLLISION(e, FALSE, FALSE);
      SET_ENTITY_COORDS(e, static_cast<float>(MsgNum(m, "x")), static_cast<float>(MsgNum(m, "y")), static_cast<float>(MsgNum(m, "z", 1000)), FALSE, FALSE, FALSE, FALSE);
    } else {
      SET_ENTITY_COLLISION(e, TRUE, TRUE);
      FREEZE_ENTITY_POSITION(e, FALSE);
    }
    // parked over Bolingbroke the player kept ending up out of the car; made invincible and ignored by peds and
    // police, it stays in (safe=0 to compare)
    bool safe = on && MsgBool(m, "safe", true);
    if (!g_free.on) SET_ENTITY_INVINCIBLE(ped, safe), SET_PLAYER_INVINCIBLE(PLAYER_ID(), safe);
    SET_EVERYONE_IGNORE_PLAYER(PLAYER_ID(), safe);
    SET_POLICE_IGNORE_PLAYER(PLAYER_ID(), safe);
    SET_ENTITY_VISIBLE(e, !on, FALSE);
    SET_ENTITY_VISIBLE(ped, !on, FALSE);
    Log("park " + std::string(on ? "at " + Num(MsgNum(m, "x")) + "," + Num(MsgNum(m, "y")) + "," + Num(MsgNum(m, "z", 1000)) : "off"));
  } else if (type == "safe") {
    // the map driver testing on its own: peds and police leave the player be and it can't be killed, so a pedestrian
    // the car touches doesn't end the test with the player shot and taken out of the car; on=0 gives that back
    bool on = MsgBool(m, "on", true);
    if (!g_free.on) SET_ENTITY_INVINCIBLE(PLAYER_PED_ID(), on), SET_PLAYER_INVINCIBLE(PLAYER_ID(), on);
    SET_EVERYONE_IGNORE_PLAYER(PLAYER_ID(), on);
    SET_POLICE_IGNORE_PLAYER(PLAYER_ID(), on);
    if (on != g_safe) Log(std::string("safe ") + (on ? "on" : "off"));
    g_safe = on;
  } else if (type == "probe") {
    // the game's highest surface under points ("x,y;x,y;..."), as GET_GROUND_Z_FOR_3D_COORD from 1500 m finds it
    std::stringstream ss(MsgStr(m, "p"));
    std::string item, out;
    while (std::getline(ss, item, ';')) {
      float x, y, z = 0;
      if (sscanf_s(item.c_str(), "%f,%f", &x, &y) != 2) continue;
      bool ok = GET_GROUND_Z_FOR_3D_COORD(x, y, 1500.0f, &z, FALSE, FALSE);
      out += (out.empty() ? "" : ";") + Num(x) + "," + Num(y) + "," + (ok ? Num(z) : std::string("none"));
    }
    Log("probe " + out);
  } else if (type == "ray") {
    // shape tests against the map and objects along segments ("x,y,z0,z1;..." vertical, or "x0,y0,z0,x1,y1,z1;..."):
    // the first surface hit from the start (under-deck shots: a deck's underside above a road); logged with id
    std::stringstream ss(MsgStr(m, "p"));
    std::string item, out;
    while (std::getline(ss, item, ';')) {
      float v[6] = {};
      int n = sscanf_s(item.c_str(), "%f,%f,%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]);
      if (n == 4) v[5] = v[3], v[3] = v[0], v[4] = v[1];
      else if (n != 6) continue;
      int test = START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE(v[0], v[1], v[2], v[3], v[4], v[5], 1 | 16, g_veh.handle, 7);
      BOOL hit = FALSE;
      Vector3 end{}, normal{};
      Entity e = 0;
      int r = GET_SHAPE_TEST_RESULT(test, &hit, &end, &normal, &e);
      out += (out.empty() ? "" : ";") + (r != 2 ? std::string("fail") : hit ? Num(end.x) + "," + Num(end.y) + "," + Num(end.z) : std::string("none"));
    }
    Log("ray " + MsgStr(m, "id") + " " + out);
  } else if (type == "waterprobe") {
    // x0= y0= x1= y1= step= (m) z= (m: the probes' top) [m=v|s|p|h|n: TEST_VERTICAL_PROBE_AGAINST_ALL_WATER (default),
    // TEST_PROBE_AGAINST_ALL_WATER down zd= m, TEST_PROBE_AGAINST_WATER down zd=, GET_WATER_HEIGHT, its NO_WAVES]
    // [f= the ALL_WATER probes' flags: 0 water only, 1 map collision blocks] [bed= m: also the bed under water points, as
    // "height/bed" ("/-" nothing within bed m, "/f" failed); needs the collision streamed in] [ms= probing a frame]
    // id= path= (written when done; a new one replaces a running one)
    WaterProbe &w = g_wprobe;
    if (w.on) Log("waterprobe " + w.id + " replaced");
    w = WaterProbe{};
    w.id = MsgStr(m, "id"), w.path = MsgStr(m, "path");
    std::string method = MsgStr(m, "m", "v");
    w.method = method.empty() ? 'v' : method[0];
    w.step = std::clamp(static_cast<float>(MsgNum(m, "step", 1)), 0.05f, 1000.0f);
    w.x0 = static_cast<float>(MsgNum(m, "x0")), w.y0 = static_cast<float>(MsgNum(m, "y0"));
    w.nx = std::clamp(static_cast<int>(std::floor((MsgNum(m, "x1", w.x0) - w.x0) / w.step + 1e-6)) + 1, 1, 4000);
    w.ny = std::clamp(static_cast<int>(std::floor((MsgNum(m, "y1", w.y0) - w.y0) / w.step + 1e-6)) + 1, 1, 4000);
    w.z = static_cast<float>(MsgNum(m, "z", 1000)), w.zd = static_cast<float>(MsgNum(m, "zd", 2000));
    w.flags = static_cast<int>(MsgNum(m, "f", 0));
    w.bed = std::clamp(static_cast<float>(MsgNum(m, "bed", 0)), 0.0f, 500.0f);
    w.budget = std::clamp(MsgNum(m, "ms", 4), 0.1, 100.0) / 1000;
    w.started = now, w.on = true;
    Log("waterprobe " + w.id + ": " + std::to_string(w.nx) + "x" + std::to_string(w.ny) + " from " + Num(w.x0) + "," + Num(w.y0) + " step " + Num(w.step) +
        " m=" + w.method + " f=" + std::to_string(w.flags) + " z=" + Num(w.z));
  } else if (type == "waves") {
    // calm=1: no waves or ripples on the sea and lakes (UpdateCalmWater); calm=0 gives the game's back
    g_calm = MsgBool(m, "calm", true);
    if (!g_calm) WATER_OVERRIDE_SET_STRENGTH(0.0f), RESET_DEEP_OCEAN_SCALER(), SET_WIND_SPEED(-1.0f);
    Log(std::string("waves: ") + (g_calm ? "calm" : "the game's"));
  } else if (type == "freecam") {
    // on=1 [x y z (m) heading pitch (deg): the pose, else the gameplay camera's or where it is] [fov] [speed (m/s)]
    // [sens (deg per mouse unit)] [hud=0|1] [day=1: midday, clear, the clock stopped; day=0 gives the old back]
    // [fly=f,r,u look=yaw,pitch secs=s: synthetic input (-1..1, deg/s) as the keys and mouse give it, for tests]; on=0 off
    // [lock=secs (up to 120; 0 gives it back): the keys and mouse leave it alone, for a script's looks]
    if (m.count("lock")) g_free.lockUntil = now + std::clamp(MsgNum(m, "lock", 0), 0.0, 120.0);
    if (!MsgBool(m, "on", true)) {
      g_free.lockUntil = 0;
      FreeCamOff(now, false);
    } else {
      FreeCamOn();
      g_free.x = static_cast<float>(MsgNum(m, "x", g_free.x));
      g_free.y = static_cast<float>(MsgNum(m, "y", g_free.y));
      g_free.z = static_cast<float>(MsgNum(m, "z", g_free.z));
      g_free.heading = WrapDeg(static_cast<float>(MsgNum(m, "heading", g_free.heading)));
      g_free.pitch = std::clamp(static_cast<float>(MsgNum(m, "pitch", g_free.pitch)), -89.0f, 89.0f);
      g_free.fov = std::clamp(static_cast<float>(MsgNum(m, "fov", g_free.fov)), 5.0f, 120.0f);
      g_free.speed = std::clamp(static_cast<float>(MsgNum(m, "speed", g_free.speed)), 0.5f, 500.0f);
      g_free.sens = std::clamp(static_cast<float>(MsgNum(m, "sens", g_free.sens)), 0.1f, 100.0f);
      g_free.hud = MsgBool(m, "hud", g_free.hud);
      if (m.count("day")) FreeCamDay(MsgBool(m, "day"));
      if (m.count("fly") || m.count("look")) {
        g_free.inF = g_free.inR = g_free.inU = g_free.inYaw = g_free.inPitch = 0;
        sscanf_s(MsgStr(m, "fly").c_str(), "%f,%f,%f", &g_free.inF, &g_free.inR, &g_free.inU);
        sscanf_s(MsgStr(m, "look").c_str(), "%f,%f", &g_free.inYaw, &g_free.inPitch);
        g_free.inputUntil = now + std::clamp(MsgNum(m, "secs", 1.0), 0.0, 30.0);
      }
      Log("freecam on at " + Num(g_free.x) + "," + Num(g_free.y) + "," + Num(g_free.z) + " heading " + Num(g_free.heading) + " pitch " +
          Num(g_free.pitch) + ", speed " + Num(g_free.speed) + (g_free.day ? ", day" : "") +
          (now < g_free.inputUntil ? ", input " + MsgStr(m, "fly") + " look " + MsgStr(m, "look") : std::string()));
    }
  } else if (type == "freelook") {
    // on=0|1: the game's first-person camera in cars looks all the way round, or within the game's own limits (free_look
    // in the ini); look=lr,ud secs=s: those look control values (-1..1) faked, for tests; view=n: the game's view in cars
    // (4 first person, 0-2 third person); probe=1: the player ped and car in memory and the car view, logged
    g_cfg.freeLook = MsgBool(m, "on", g_cfg.freeLook);
    if (m.count("look")) {
      g_lookTest.lr = g_lookTest.ud = 0;
      sscanf_s(MsgStr(m, "look").c_str(), "%f,%f", &g_lookTest.lr, &g_lookTest.ud);
      g_lookTest.until = now + std::clamp(MsgNum(m, "secs", 1.0), 0.0, 30.0);
    }
    if (m.count("view")) SET_FOLLOW_VEHICLE_CAM_VIEW_MODE(static_cast<int>(MsgNum(m, "view", 4)));
    if (MsgBool(m, "probe", false)) {
      using BaseFn = uint8_t *(*)(int);
      static auto base = reinterpret_cast<BaseFn>(GetProcAddress(GetModuleHandleW(L"ScriptHookV.dll"), "?getScriptHandleBaseAddress@@YAPEAEH@Z"));
      char b[240];
      snprintf(b, sizeof(b), "free look probe: ped %p, car %p, car view %d, first-person car camera %s", base ? static_cast<void *>(base(PLAYER_PED_ID())) : nullptr,
               base && g_veh.handle ? static_cast<void *>(base(g_veh.handle)) : nullptr, GET_FOLLOW_VEHICLE_CAM_VIEW_MODE(),
               IS_CINEMATIC_FIRST_PERSON_VEHICLE_INTERIOR_CAM_RENDERING() ? "rendering" : "not rendering");
      Log(b + std::string(", hands ") + (g_hands.playing ? "playing" : "not playing") + ", driven " + (g_ctl.wasLive || g_ai.on ? "yes" : "no"));
      povlook::ProbeCameras(Log);
    }
    Log(std::string("free look ") + (g_cfg.freeLook ? "on" : "off") + (now < g_lookTest.until ? ", look input " + MsgStr(m, "look") : std::string()) +
        (m.count("view") ? ", car view " + MsgStr(m, "view") : std::string()));
  } else if (type == "pins") {
    // p: "x,y;x,y;..." (empty clears), height: the vertical lines' length (m)
    g_pins.clear();
    g_pinHeight = std::clamp(static_cast<float>(MsgNum(m, "height", g_pinHeight)), 0.5f, 500.0f);
    std::stringstream ss(MsgStr(m, "p"));
    std::string item;
    while (std::getline(ss, item, ';')) {
      float x, y;
      if (sscanf_s(item.c_str(), "%f,%f", &x, &y) == 2) g_pins.push_back({x, y, NAN});
    }
    Log("pins: " + std::to_string(g_pins.size()) + ", " + Num(g_pinHeight) + " m tall");
  } else if (type == "flags") {
    // f: "x,y,z,kind,heading,pitch,label;..." (empty clears): z "nan" for the ground's, kind n | c | o | i (the page's
    // flag states), heading and pitch (deg) "nan" for a flag with no view of its own
    g_flags.clear();
    std::stringstream ss(MsgStr(m, "f"));
    std::string item;
    while (std::getline(ss, item, ';')) {
      Flag f{0, 0, NAN, NAN, NAN, 'n', ""};
      char z[32] = "", hd[32] = "", pt[32] = "", kind = 'n';
      int used = 0;
      if (sscanf_s(item.c_str(), "%f,%f,%31[^,],%c,%31[^,],%31[^,],%n", &f.x, &f.y, z, 32, &kind, 1, hd, 32, pt, 32, &used) < 6) continue;
      if (sscanf_s(z, "%f", &f.z) != 1 || z[0] == 'n') f.z = NAN;
      if (sscanf_s(hd, "%f", &f.heading) != 1 || hd[0] == 'n') f.heading = NAN;
      if (sscanf_s(pt, "%f", &f.pitch) != 1 || pt[0] == 'n') f.pitch = NAN;
      f.kind = kind;
      if (used > 0) f.label = item.substr(used, 400);
      g_flags.push_back(f);
    }
  } else if (type == "topcam") {
    g_top.on = MsgBool(m, "on", true);
    g_top.abs = MsgBool(m, "abs", false);
    g_top.height = std::clamp(static_cast<float>(MsgNum(m, "height", g_top.height)), g_top.abs ? 1.0f : 3.0f, 300.0f);
    g_top.fov = std::clamp(static_cast<float>(MsgNum(m, "fov", g_top.fov)), 5.0f, 120.0f);
    g_top.heading = static_cast<float>(MsgNum(m, "heading", g_top.heading));
    g_top.pitch = std::clamp(static_cast<float>(MsgNum(m, "pitch", -90.0)), -90.0f, 30.0f);
    g_top.hud = MsgBool(m, "hud", g_top.hud);
    g_top.dof = static_cast<float>(MsgNum(m, "dof", g_top.dof));
    g_top.top = MsgBool(m, "top", false);
    g_top.tw = static_cast<float>(MsgNum(m, "tw", 0));
    g_top.th = static_cast<float>(MsgNum(m, "th", 0));
    g_top.lod = std::clamp(static_cast<float>(MsgNum(m, "lod", g_top.lod)), -1.0f, 10.0f);
    double x = MsgNum(m, "x", NAN), y = MsgNum(m, "y", NAN);
    g_top.follow = std::isnan(x) || std::isnan(y);
    g_top.zref = static_cast<float>(MsgNum(m, "z", NAN));
    if (!g_top.follow) g_top.x = static_cast<float>(x), g_top.y = static_cast<float>(y);
    Log("topcam " + std::string(g_top.on ? "on" : "off") + (g_top.follow ? " over the car" : " at " + Num(x) + "," + Num(y)) + ", height " +
        Num(g_top.height) + ", heading " + Num(g_top.heading) + ", fov " + Num(g_top.fov));
  } else if (type == "gpsroute") {
    // our route on the game's map: on, colour (HUD colour), max (points), radar and map (line widths), take (the map's
    // waypoint held off the map meanwhile, as GTA's own route line to it can't be hidden; take=0 leaves both lines),
    // dist (GTA's sat-nav by the minimap left on)
    bool dist = MsgBool(m, "dist", g_gps.dist);
    if (g_gps.shown && dist != g_gps.dist) g_gps.gap = 3;
    g_gps.dist = dist;
    g_gps.on = MsgBool(m, "on", g_gps.on);
    g_gps.colour = static_cast<int>(MsgNum(m, "colour", g_gps.colour));
    g_gps.max = std::clamp(static_cast<int>(MsgNum(m, "max", g_gps.max)), 2, 2000);
    g_gps.take = MsgBool(m, "take", g_gps.take);
    g_gps.radar = static_cast<int>(MsgNum(m, "radar", g_gps.radar));
    g_gps.map = static_cast<int>(MsgNum(m, "map", g_gps.map));
    if (!g_gps.on) g_gps.pts.clear();
    ShowGpsRoute();
    Log("gps route " + std::string(g_gps.on ? "on" : "off") + ", colour " + std::to_string(g_gps.colour) + ", max " + std::to_string(g_gps.max) +
        ", sat-nav " + (g_gps.dist ? "left on" : "hidden"));
  } else if (type == "gpsPoints") {
    if (!g_gps.on) return;
    g_gps.pts = ParsePoints(MsgStr(m, "p"));
    ShowGpsRoute();
  } else if (type == "gtadirs") {
    g_dirs.on = MsgBool(m, "on", true);
    g_dirs.x = static_cast<float>(MsgNum(m, "x", g_dirs.x));
    g_dirs.y = static_cast<float>(MsgNum(m, "y", g_dirs.y));
    g_dirs.z = static_cast<float>(MsgNum(m, "z", g_dirs.z));
    g_dirs.next = 0;
    g_dirs.direction = -1;
  } else if (type == "reset") {
    // restarts one part of the openpilot camera pipeline (hook, capture or camera), each recreated next tick
    std::string part = MsgStr(m, "part");
    if (part == "hook" && g_hook == Hook::On) {
      present_hook::Uninstall();
      g_hook = Hook::Off;
      g_capture.Stop();
    } else if (part == "capture") {
      g_capture.Stop();
    } else if (part == "camera") {
      ReleaseCamera();
    }
    Log("reset " + part);
  } else if (type == "engage") {
    g_engagePresses++;  // as if the engage key were pressed
  } else if (type == "mark") {
    g_markPresses++;  // as if the mark key were pressed
  } else if (type == "record") {
    g_rec.want = m.count("on") ? (MsgBool(m, "on") ? 1 : 0) : (g_rec.on ? 0 : 1);  // as the record key, or on or off
  } else if (type == "recHave") {
    // the bridge has this recording's first n samples (any fewer than it was sent: they are sent again)
    if (static_cast<int>(MsgNum(m, "id", -1)) == g_rec.id) g_rec.have = std::min(static_cast<size_t>(std::max(MsgNum(m, "n", 0), 0.0)), g_rec.pts.size());
  } else if (type == "markReady") {
    g_markReady = true;  // the bridge has its pictures of a mark: the note's text box may open
  } else if (type == "markNote") {
    // tests: the text box closed as Enter closes it, with this note (posted keys never reach the game's text box)
    CANCEL_ONSCREEN_KEYBOARD();
    if (g_typing) g_markNote = MsgStr(m, "note"), (g_markReport ? g_reportNotes : g_markPresses)++, g_typing = false, g_markAsk = 0;
    Log("markNote: the text box closed");
  } else if (type == "cruise") {
    // as if the cruise speed keys were pressed: up or down, by 5 with five=1
    auto &k = MsgStr(m, "dir") == "up" ? g_speedUp : g_speedDown;
    (MsgBool(m, "five") ? k.presses5 : k.presses) += static_cast<int>(MsgNum(m, "times", 1));
  } else if (type == "trim" && g_veh.handle) {
    if (m.count("interior")) SetInterior(g_veh.handle, static_cast<int>(MsgNum(m, "interior")));
    if (m.count("dashboard")) SET_VEHICLE_EXTRA_COLOUR_6(g_veh.handle, static_cast<int>(MsgNum(m, "dashboard")));
    if (m.count("chrome")) {
      g_cfg.model3Chrome = MsgBool(m, "chrome");  // and for the next Model 3s the plugin spawns
      SetModel3Trim(g_veh.handle, g_cfg.model3Chrome);
    }
    Log("trim interior " + Num(MsgNum(m, "interior", -1)) + " dashboard " + Num(MsgNum(m, "dashboard", -1)) + " chrome " +
        (g_cfg.model3Chrome ? "on" : "off"));
  } else if (type == "extra" && g_veh.handle) {
    // id=N on=1|0: one of the car's switchable parts (the Model 3's chrome trim or its matte black delete)
    int id = static_cast<int>(MsgNum(m, "id"));
    if (!DOES_EXTRA_EXIST(g_veh.handle, id)) {
      Log("extra " + std::to_string(id) + ": the car has none");
    } else {
      SET_VEHICLE_EXTRA(g_veh.handle, id, !MsgBool(m, "on"));
      Log("extra " + std::to_string(id) + (IS_VEHICLE_EXTRA_TURNED_ON(g_veh.handle, id) ? " on" : " off"));
    }
  } else if (type == "paint" && g_veh.handle) {
    int r = static_cast<int>(MsgNum(m, "r")), g = static_cast<int>(MsgNum(m, "g")), b = static_cast<int>(MsgNum(m, "b"));
    int paintType = static_cast<int>(MsgNum(m, "finish", 1));  // metallic
    SET_VEHICLE_MOD_KIT(g_veh.handle, 0);
    SET_VEHICLE_MOD_COLOR_1(g_veh.handle, paintType, 0, 0);
    SET_VEHICLE_MOD_COLOR_2(g_veh.handle, paintType, 0);
    SET_VEHICLE_CUSTOM_PRIMARY_COLOUR(g_veh.handle, r, g, b);
    // the secondary colour, which many cars use for trim; the same as the primary unless given
    int sr = static_cast<int>(MsgNum(m, "sr", r)), sg = static_cast<int>(MsgNum(m, "sg", g)), sb = static_cast<int>(MsgNum(m, "sb", b));
    SET_VEHICLE_CUSTOM_SECONDARY_COLOUR(g_veh.handle, sr, sg, sb);
    Log("paint " + std::to_string(r) + "," + std::to_string(g) + "," + std::to_string(b) + " secondary " + std::to_string(sr) + "," +
        std::to_string(sg) + "," + std::to_string(sb) + " finish " + std::to_string(paintType));
  } else if (type == "latlog") {
    g_latLogUntil = now + MsgNum(m, "secs", 10);
  } else if (type == "indicator") {
    PressArrow(MsgStr(m, "side") == "right");  // as if the indicator key were pressed
  } else if (type == "steergain") {
    // schedule=0 goes back to one gain for all speeds (for A/B tests); either way the fit starts over
    ResetCurvGain(MsgBool(m, "schedule", true));
    Log(std::string("steering gain ") + (g_curvGain.schedule ? "scheduled by speed" : "unscheduled") + ", from " + Num(g_curvGain.low));
  } else if (type == "lon") {
    // the pedals' settings (gta5op.ini's keys of the same names), live: for measuring a car, and A/B tests
    g_cfg.coastAccel = static_cast<float>(MsgNum(m, "coast_accel", g_cfg.coastAccel));
    g_cfg.coastPerSpeed = static_cast<float>(MsgNum(m, "coast_per_speed", g_cfg.coastPerSpeed));
    g_cfg.brakeGain = static_cast<float>(MsgNum(m, "brake_gain", g_cfg.brakeGain));
    g_cfg.throttleEdge = static_cast<float>(MsgNum(m, "throttle_edge", g_cfg.throttleEdge));
    g_cfg.throttleEdgeDrive = static_cast<float>(MsgNum(m, "throttle_edge_drive", g_cfg.throttleEdgeDrive));
    g_cfg.brakeEdge = static_cast<float>(MsgNum(m, "brake_edge", g_cfg.brakeEdge));
    g_cfg.brakeEdgeGain = static_cast<float>(MsgNum(m, "brake_edge_gain", g_cfg.brakeEdgeGain));
    g_cfg.pedalPulse = static_cast<int>(MsgNum(m, "pedal_pulse", g_cfg.pedalPulse));
    g_cfg.holdSpeed = static_cast<float>(MsgNum(m, "hold_speed", g_cfg.holdSpeed));
    g_cfg.reverseGain = static_cast<float>(MsgNum(m, "reverse_gain", g_cfg.reverseGain));
    g_cfg.brakeLights = MsgBool(m, "brake_lights", g_cfg.brakeLights);
    Log("lon: coast " + Num(g_cfg.coastAccel) + " + " + Num(g_cfg.coastPerSpeed) + " v, brake gain " + Num(g_cfg.brakeGain) + ", throttle edge " + Num(g_cfg.throttleEdge) +
        " giving " + Num(g_cfg.throttleEdgeDrive) + ", brake edge " + Num(g_cfg.brakeEdge) + " giving " + Num(g_cfg.brakeEdgeGain) + ", pulse " + std::to_string(g_cfg.pedalPulse) +
        ", hold under " + Num(g_cfg.holdSpeed) + ", reverse gain " + Num(g_cfg.reverseGain) + ", brake lights " + (g_cfg.brakeLights ? "on" : "off"));
  } else if (type == "steertest") {
    g_test.bias = static_cast<float>(MsgNum(m, "bias", 0.1));
    g_test.throttle = static_cast<float>(MsgNum(m, "throttle", 0.3));
    g_test.brake = static_cast<float>(MsgNum(m, "brake", 0.0));
    g_test.share = static_cast<float>(MsgNum(m, "share", 1.0));
    g_test.frames = static_cast<int>(MsgNum(m, "frames", 1));
    g_test.until = now + MsgNum(m, "secs", 2.0);
    g_test.nextLog = now;
  } else if (type == "lead") {
    RemoveLead();
    if (m.count("clear")) ClearModel(GET_HASH_KEY(MsgStr(m, "clear").c_str()), 200.0f);
    if (!MsgBool(m, "remove")) {
      g_lead.dist = static_cast<float>(MsgNum(m, "dist", 30));
      g_lead.speed = static_cast<float>(MsgNum(m, "speed", 0));
      std::string model = MsgStr(m, "model");
      g_lead.model = GET_HASH_KEY(model.empty() ? "sultan" : model.c_str());
      REQUEST_MODEL(g_lead.model);
      g_lead.loading = true;
      g_lead.t = now;
    }
  } else if (type == "spawn") {
    SpawnMessage(m, now);
  } else if (type == "despawn") {
    if (MsgBool(m, "all")) DespawnAll("asked");
    else Despawn(static_cast<int>(MsgNum(m, "id", -1)));
  } else if (type == "leadspeed" && g_lead.driver && DOES_ENTITY_EXIST(g_lead.veh)) {
    // a new speed for the moving lead; near 0 it pulls up and waits, as in a queue
    float v = static_cast<float>(MsgNum(m, "v", g_lead.speed));
    SET_VEHICLE_MAX_SPEED(g_lead.veh, std::max(v, 0.01f));
    SET_DRIVE_TASK_CRUISE_SPEED(g_lead.driver, std::max(v, 0.01f));
    SET_VEHICLE_HANDBRAKE(g_lead.veh, v < 0.5f);
  } else if (type == "waypoint") {
    ReleaseWaypoint(false);  // a held one is replaced or cleared too
    if (MsgBool(m, "off")) SET_WAYPOINT_OFF();
    else SET_NEW_WAYPOINT(static_cast<float>(MsgNum(m, "x")), static_cast<float>(MsgNum(m, "y")));
  } else if (type == "ai") {
    // the AI driver: on=1|0; x, y, z its target (clear=1 drops it: the waypoint, else wandering); speed (m/s cap), style,
    // ability, aggr, stop (m, the target's stop range), task (longrange, coord or wander), straight (m, coord's straight
    // line distance), indicator (left, right or off)
    Ped ped = PLAYER_PED_ID();
    if (m.count("on")) {
      if (!MsgBool(m, "on")) AiOff(ped, "asked");
      else if (!g_ai.on) AiOn(ped);
    }
    if (m.count("speed")) {
      g_ai.speed = std::clamp(static_cast<float>(MsgNum(m, "speed")), 0.0f, 70.0f);
      g_ai.speedPending = true;
    }
    if (m.count("style")) {
      g_ai.style = static_cast<int>(static_cast<int64_t>(MsgNum(m, "style")));
      g_ai.stylePending = true;
    }
    g_ai.ability = std::clamp(static_cast<float>(MsgNum(m, "ability", g_ai.ability)), 0.0f, 1.0f);
    g_ai.aggressiveness = std::clamp(static_cast<float>(MsgNum(m, "aggr", g_ai.aggressiveness)), 0.0f, 1.0f);
    g_ai.stopRange = static_cast<float>(MsgNum(m, "stop", g_ai.stopRange));
    g_ai.straightLine = static_cast<float>(MsgNum(m, "straight", g_ai.straightLine));
    if (m.count("task")) g_ai.task = MsgStr(m, "task");
    if (MsgBool(m, "clear")) g_ai.hasTarget = false;
    if (m.count("x") && m.count("y")) {
      g_ai.target.x = static_cast<float>(MsgNum(m, "x"));
      g_ai.target.y = static_cast<float>(MsgNum(m, "y"));
      g_ai.target.z = static_cast<float>(MsgNum(m, "z", g_m.pos.z));
      g_ai.hasTarget = true;
    }
    if (m.count("arrows")) g_bridgeArrows = MsgStr(m, "arrows") == "bridge";
    if (m.count("indicator")) {
      std::string side = MsgStr(m, "indicator");
      SetIndicator(side == "left" ? 1 : side == "right" ? 2 : 0);
    }
  } else if (type == "hands") {
    // {"type": "hands", "on": 0|1, "dict": .., "clip": .., "flag": n, "ik": 0|1, "scripted": 0|1, "filter": .., "aimFilter": .., "fpAim": 0|1}: the driver's pose while the car is driven for them
    g_hands.want = MsgBool(m, "on", g_hands.want);
    if (m.count("dict")) g_hands.dict = MsgStr(m, "dict");
    if (m.count("clip")) g_hands.clip = MsgStr(m, "clip");
    g_hands.flag = static_cast<int>(MsgNum(m, "flag", g_hands.flag));
    g_hands.armIk = MsgBool(m, "ik", g_hands.armIk);
    g_hands.scripted = MsgBool(m, "scripted", g_hands.scripted);
    if (m.count("filter")) g_hands.filter = MsgStr(m, "filter");
    if (m.count("aimFilter")) g_hands.aimFilter = MsgStr(m, "aimFilter");
    g_hands.aimHold = static_cast<float>(MsgNum(m, "aimHold", g_hands.aimHold));
    g_hands.say = MsgBool(m, "say", g_hands.say);
    g_cfg.handsFpAim = MsgBool(m, "fpAim", g_cfg.handsFpAim);
    Log("hands " + std::string(g_hands.want ? "off the wheel: " : "left alone: ") + g_hands.dict + " / " + g_hands.clip + ", flag " + std::to_string(g_hands.flag) +
        ", arm ik " + (g_hands.armIk ? "on" : "off") + (g_cfg.handsFpAim ? ", all let go while aiming unarmed in first person" : "") + (g_hands.scripted ? ", masks " + g_hands.filter + " kept, " + g_hands.aimFilter + " let go while aiming and " + Num(g_hands.aimHold) + " s after" : std::string(", whole upper body")));
  } else if (type == "gates") {
    SetGates(MsgStr(m, "list"));
    Log("gates: " + std::to_string(g_gates.list.size()) + " places watched");
  } else if (type == "gateprobe") {
    GateProbe(MsgStr(m, "id"), static_cast<float>(MsgNum(m, "x")), static_cast<float>(MsgNum(m, "y")), static_cast<float>(MsgNum(m, "z")),
              std::clamp(static_cast<float>(MsgNum(m, "r", 10.0)), 0.5f, 60.0f));
  } else if (type == "gas") {
    g_testGasUntil = now + MsgNum(m, "secs", 1.0);  // as if the driver pressed the gas
  } else if (type == "lights") {
    // rec=path secs=s (up to 3600; 0 stops): the lights and witness blocks added to the file as they change (RecordLights)
    g_lightsRec.path = MsgStr(m, "rec");
    g_lightsRec.last.clear();
    g_lightsRec.until = g_lightsRec.path.empty() ? 0 : now + std::clamp(MsgNum(m, "secs", 60), 0.0, 3600.0);
    Log("lights recorded to " + g_lightsRec.path + " for " + Num(g_lightsRec.until > now ? g_lightsRec.until - now : 0) + " s");
  } else if (type == "traffic") {
    // on=0 clears and stops traffic; density multipliers, held each frame until changed: vehicles (random= follows it
    // unless given), parked, peds (scenario= follows it unless given); reset=1 lets the game choose again
    bool wasOff = g_noTraffic;
    g_noTraffic = !MsgBool(m, "on", true);
    int culled = 0;
    if (g_noTraffic) {
      TrafficSources(false);
      ClearModel(0, 300.0f);  // any model
      culled = CullTraffic(true);
    } else if (wasOff) {
      TrafficSources(true);
    }
    Density &d = g_density;
    auto mult = [&](const char *key, float fallback) { return std::clamp(static_cast<float>(MsgNum(m, key, fallback)), 0.0f, 3.0f); };
    if (MsgBool(m, "reset")) d = Density{};
    if (m.count("vehicles") || m.count("random") || m.count("parked") || m.count("peds") || m.count("scenario")) {
      d.set = true;
      d.vehicles = mult("vehicles", d.vehicles);
      d.random = mult("random", m.count("vehicles") ? d.vehicles : d.random);
      d.parked = mult("parked", d.parked);
      d.peds = mult("peds", d.peds);
      d.scenario = mult("scenario", m.count("peds") ? d.peds : d.scenario);
    }
    Log(std::string("traffic ") + (g_noTraffic ? "off" : "on") + (d.set ? ", vehicles " + Num(d.vehicles) + ", random " + Num(d.random) +
        ", parked " + Num(d.parked) + ", peds " + Num(d.peds) + ", scenario " + Num(d.scenario) : "") +
        (g_noTraffic ? ", " + std::to_string(culled) + " moving cleared" : ""));
  } else if (type == "shadows") {
    // cascade shadow settings and a timecycle modifier (bounds=, sample=, aircraft=, depth=, depth_value=, tracker=,
    // timecycle=, strength=); reset=1 puts the game's back
    Shadows &s = g_shadows;
    if (MsgBool(m, "reset")) {
      s = Shadows{};
      CASCADE_SHADOWS_INIT_SESSION();
      CASCADE_SHADOWS_CLEAR_SHADOW_SAMPLE_TYPE();
      CLEAR_TIMECYCLE_MODIFIER();
    } else {
      s.set = true;
      s.boundsScale = static_cast<float>(MsgNum(m, "bounds", s.boundsScale));
      if (m.count("sample")) s.sample = MsgStr(m, "sample");
      s.aircraft = static_cast<int>(MsgNum(m, "aircraft", s.aircraft));
      s.dynamicDepth = static_cast<int>(MsgNum(m, "depth", s.dynamicDepth));
      s.depthValue = static_cast<float>(MsgNum(m, "depth_value", s.depthValue));
      s.tracker = static_cast<int>(MsgNum(m, "tracker", s.tracker));
      if (m.count("timecycle")) {
        s.timecycle = MsgStr(m, "timecycle");
        if (s.timecycle.empty()) CLEAR_TIMECYCLE_MODIFIER();
      }
      s.strength = static_cast<float>(MsgNum(m, "strength", s.strength));
      if (s.sample.empty()) CASCADE_SHADOWS_CLEAR_SHADOW_SAMPLE_TYPE();
    }
    Log("shadows: " + std::string(s.set ? "set" : "reset") + ", bounds " + Num(s.boundsScale) + ", sample " + s.sample + ", aircraft " +
        std::to_string(s.aircraft) + ", depth " + std::to_string(s.dynamicDepth) + " " + Num(s.depthValue) + ", tracker " +
        std::to_string(s.tracker) + ", timecycle " + s.timecycle + " " + Num(s.strength));
  } else if (type == "world") {
    // a repeatable scene for tests: the time of day (hour, minute), the weather held (weather=, at once or over
    // transition= s; clear=1 lets the game's weather cycle again), the rain and puddles (rain=0-1, -1 the weather's
    // own), and the clock stopped with freeze=1
    if (m.count("hour"))
      SET_CLOCK_TIME(std::clamp(static_cast<int>(MsgNum(m, "hour")), 0, 23), std::clamp(static_cast<int>(MsgNum(m, "minute", 0)), 0, 59), 0);
    if (MsgBool(m, "clear")) {
      CLEAR_OVERRIDE_WEATHER();
      CLEAR_WEATHER_TYPE_PERSIST();
      g_world.weather.clear();
    }
    std::string weather;
    for (char c : MsgStr(m, "weather"))
      if (isalnum(static_cast<unsigned char>(c)) || c == '_') weather += static_cast<char>(toupper(static_cast<unsigned char>(c)));
    if (!weather.empty()) {
      g_world.weather = weather;
      g_world.transition = std::max(0.0f, static_cast<float>(MsgNum(m, "transition", 0)));
      if (g_world.transition > 0) {
        CLEAR_OVERRIDE_WEATHER();  // an override holds the weather it names, at once
        SET_WEATHER_TYPE_OVERTIME_PERSIST(weather.c_str(), g_world.transition);
      } else {
        SET_WEATHER_TYPE_NOW_PERSIST(weather.c_str());
        SET_OVERRIDE_WEATHER(weather.c_str());
      }
    }
    if (m.count("rain")) {
      g_world.rain = std::clamp(static_cast<float>(MsgNum(m, "rain")), -1.0f, 1.0f);
      SET_RAIN(g_world.rain < 0 ? -1.0f : g_world.rain);
    }
    if (m.count("freeze")) {
      g_world.frozen = MsgBool(m, "freeze");
      PAUSE_CLOCK(g_world.frozen);
    }
    Log("world: hour " + Num(MsgNum(m, "hour", -1)) + ", weather " + weather + ", transition " + Num(g_world.transition) + ", rain " +
        Num(MsgNum(m, "rain", -2)) + ", freeze " + Num(MsgNum(m, "freeze", -1)));
  } else if (type == "setup") {
    Setup s;
    s.x = static_cast<float>(MsgNum(m, "x", NAN));
    s.y = static_cast<float>(MsgNum(m, "y", NAN));
    s.z = static_cast<float>(MsgNum(m, "z", NAN));
    s.speed = static_cast<float>(MsgNum(m, "speed", 0));
    s.minLanes = static_cast<int>(MsgNum(m, "lanes", 0));
    s.heading = static_cast<float>(MsgNum(m, "heading", NAN));
    s.lane = static_cast<int>(MsgNum(m, "lane", -1));
    s.laneX = static_cast<float>(MsgNum(m, "laneX", NAN));
    s.laneY = static_cast<float>(MsgNum(m, "laneY", NAN));
    s.laneZ = static_cast<float>(MsgNum(m, "laneZ", NAN));
    s.laneHeading = static_cast<float>(MsgNum(m, "laneHeading", NAN));
    s.t = now;
    std::string model = MsgStr(m, "model");
    if (!model.empty()) {
      // a name, or a hash as the ini's per-model keys write it (0x...), for add-on cars
      s.model = model.rfind("0x", 0) == 0 ? static_cast<Hash>(std::strtoul(model.c_str(), nullptr, 16)) : GET_HASH_KEY(model.c_str());
      REQUEST_MODEL(s.model);
      s.step = 1;
    } else if (!std::isnan(s.x)) {
      s.step = 2;
    }
    if (m.count("hour")) SET_CLOCK_TIME(static_cast<int>(MsgNum(m, "hour")), 0, 0);
    std::string weather = MsgStr(m, "weather");
    if (!weather.empty()) SET_WEATHER_TYPE_NOW_PERSIST(weather.c_str());
    if (m.count("fix") && g_veh.handle) {
      SET_VEHICLE_FIXED(g_veh.handle);
      ProtectFromDamage(g_veh.handle);
    }
    g_setup = s;
  }
}

void SendFrame(std::vector<uint8_t> &&frames, double t) {
  std::string state;
  {
    std::lock_guard lk(g_stateMutex);
    state = g_state;
  }
  std::string header = "{\"type\":\"frame\",\"t\":" + Num(t) + ",\"width\":" + std::to_string(CAM_W) + ",\"height\":" +
                       std::to_string(CAM_H) + ",\"views\":[\"road\",\"wide\"],\"state\":" + state + "}";
  g_link.SendFrame(header, std::move(frames));
  g_lastFrameAt = QpcSeconds();
}

void SendState(double t) {
  std::string state;
  {
    std::lock_guard lk(g_stateMutex);
    state = g_state;
  }
  g_link.SendFrame("{\"type\":\"state\",\"t\":" + Num(t) + ",\"state\":" + state + "}", {});
}

}  // namespace

extern "C" __declspec(dllexport) void CoreInit(const CoreHost *host) {
  shv::api = *host->api;
  g_dir = host->dir;
  ReadConfig();
  g_gps.on = g_cfg.gpsRoute;
  g_lamps.on = g_cfg.lampFix;
  if (std::ifstream f(DebugLevelPath()); f >> g_debug.kept) g_debug.kept = std::clamp(g_debug.kept, 0, 4);
  else g_debug.kept = -1;
  Log("init: core " + CoreFile() + ", build " GTA5OP_BUILD ", bridge " + (g_cfg.bridge.empty() ? std::string("from ") + BRIDGE_FILE : g_cfg.bridge) + ", vfov " + Num(g_cfg.vfov) +
      ", lens " + (g_cfg.lens ? "on" : "off"));
  TakeTraffic();
  g_link.Start(BridgeAddress, Log);
}

extern "C" __declspec(dllexport) void CoreTick() {
  PaceTick();
  double now = QpcSeconds();
  float dt = GET_FRAME_TIME();
  for (auto &m : g_link.TakeMessages()) HandleMessage(m, now);

  static bool scriptHook = false;
  if (!scriptHook) scriptHook = (script_hook::Install(Log), true);
  script_hook::Update();
  ortho::Update();

  Ped ped = PLAYER_PED_ID();
  if (g_setup.step) StepSetup(ped, now);
  StepLead(now);
  StepSwap(ped, now);
  if (g_shadows.set) {
    const Shadows &s = g_shadows;
    if (s.boundsScale >= 0) CASCADE_SHADOWS_SET_CASCADE_BOUNDS_SCALE(s.boundsScale);
    if (!s.sample.empty()) CASCADE_SHADOWS_SET_SHADOW_SAMPLE_TYPE(s.sample.c_str());
    if (s.aircraft >= 0) CASCADE_SHADOWS_SET_AIRCRAFT_MODE(s.aircraft);
    if (s.dynamicDepth >= 0) CASCADE_SHADOWS_SET_DYNAMIC_DEPTH_MODE(s.dynamicDepth);
    if (s.depthValue >= 0) CASCADE_SHADOWS_SET_DYNAMIC_DEPTH_VALUE(s.depthValue);
    if (s.tracker >= 0) CASCADE_SHADOWS_ENABLE_ENTITY_TRACKER(s.tracker);
    if (!s.timecycle.empty()) SET_TIMECYCLE_MODIFIER(s.timecycle.c_str()), SET_TIMECYCLE_MODIFIER_STRENGTH(s.strength);
  }
  if (g_noTraffic || g_density.set) {
    const Density &d = g_noTraffic ? Density{true, 0, 0, 0, 0, 0} : g_density;
    SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(d.vehicles);
    SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(d.random);
    SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(d.parked);
    SET_PED_DENSITY_MULTIPLIER_THIS_FRAME(d.peds);
    SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME(d.scenario, d.scenario);
  }
  static double nextCull = 0;
  if (g_noTraffic && now >= nextCull) {
    nextCull = now + CULL_EVERY;
    TrafficSources(false);  // again, in case a script turned them back on
    if (int culled = CullTraffic(false)) Log("traffic off: " + std::to_string(culled) + " moving cleared");
  }
  Vehicle v = IS_PED_IN_ANY_VEHICLE(ped, FALSE) ? GET_VEHICLE_PED_IS_IN(ped, FALSE) : 0;
  if (v != g_veh.handle) OnVehicleChanged(v);
  if (v && g_veh.dashcamAt > 0 && now >= g_veh.dashcamAt) {
    g_veh.dashcamAt = 0;
    if (g_mount.mode == "dashcam") DashcamMount();
  }

  bool connected = g_link.Connected();
  if (!connected) g_framesCmd = -1, g_connectedAt = now;
  // what the driver placed is its own: a restarted bridge knows none of it
  static bool wasConnected = false;
  if (connected != wasConnected) DespawnAll(connected ? "the bridge connected" : "the bridge went");
  wasConnected = connected;
  StepSpawns(now);
  bool decided = g_framesCmd >= 0 || now - g_connectedAt >= FRAMES_GRACE;
  if (connected && decided && (g_framesCmd != 0) != g_frames) {
    g_frames = g_framesCmd != 0;
    Log(!g_frames ? "frames off: nothing takes them, the state goes alone"
        : g_framesCmd > 0 ? "frames on: something takes them"
                          : "frames on: no frames command (a bridge without the relay)");
  }
  bool want = connected && decided && g_frames && v != 0 && !g_free.on;
  if (!g_frames && g_capture.Running() && !g_capture.HookMode()) g_capture.Stop();  // the window capture costs even idle
  if (want && !g_cam) ActivateCamera();
  else if (!want && g_cam) ReleaseCamera();

  // the top camera's grabs take the player's frames from the present hook too, with or without openpilot's
  if (g_cfg.interleave && g_cfg.presentHook && g_hook == Hook::Off && (want || g_top.on || g_free.on))
    g_hook = present_hook::Install(Log, [](const HookFrame &f) { g_capture.ProcessShared(f); }) ? Hook::On : Hook::Failed;
  bool hooked = g_cfg.interleave && g_cfg.presentHook && g_hook == Hook::On;
  CaptureConfig cc;
  cc.vfovDeg = g_cfg.vfov;
  cc.roadVfovDeg = g_cfg.roadVfov;
  cc.wideVfovDeg = g_cfg.wideVfov;
  cc.lens = g_cfg.lens;
  if (want && hooked && !g_capture.HookMode()) {
    g_capture.StartHook(cc, SendFrame, Log);
  } else if (want && !hooked && (!g_capture.Running() || g_capture.HookMode()) && !g_captureFailed) {
    HWND hwnd = FindGameWindow();
    if (hwnd) g_captureFailed = !g_capture.Start(hwnd, cc, SendFrame, Log);
  }
  g_capture.SetEnabled(want);
  g_capture.SetMarker(g_cfg.interleave && !hooked);
  present_hook::SetEnabled((want || g_top.on || g_free.on) && hooked);

  script_hook::SetOverride(g_cam != 0);
  UpdateTopCam(v);
  UpdateFreeCam(now, dt);
  povlook::Step(g_cfg.freeLook, Log);
  if (now < g_lookTest.until) SET_CONTROL_VALUE_NEXT_FRAME(0, INPUT_LOOK_LR, g_lookTest.lr), SET_CONTROL_VALUE_NEXT_FRAME(0, INPUT_LOOK_UD, g_lookTest.ud);
  UpdateWaterProbe(now);
  UpdateCalmWater();
  int view = g_cam ? UpdateCameraFrame(now, dt, hooked && g_cfg.splitViews) : -1;
  if (view < 0 && g_top.on && !g_top.hud) HIDE_HUD_AND_RADAR_THIS_FRAME();
  StepShot(now);
  if (view < 0 && g_shot.on && g_shot.hud) HIDE_HUD_AND_RADAR_THIS_FRAME(), HIDE_HELP_TEXT_THIS_FRAME(), THEFEED_HIDE_THIS_FRAME();
  // The wide lens reaches the radar in the corner, so the capture blacks it out. Hiding the radar on openpilot's frames
  // moves the feed down onto its place and back, so notifications jump on the player's screen.
  if (IS_RADAR_HIDDEN()) {
    g_capture.SetRadarMask(0.0f, 1.0f);
  } else {
    float right, top;
    RadarCorner(right, top);
    g_capture.SetRadarMask(right, top);
    static float loggedRight = -1, loggedTop = -1;
    if (std::abs(right - loggedRight) > 0.002f || std::abs(top - loggedTop) > 0.002f) {
      Log("radar masked from the capture: x < " + Num(right) + ", y > " + Num(top));
      loggedRight = right, loggedTop = top;
    }
  }
  if (view >= 0) {
    // help text would cover the marker. Hiding the rest of the HUD or the feed for a frame restarts their animations
    // (the radio station's name never shows), so the feed is hidden only where the frames reach the screen.
    HIDE_HELP_TEXT_THIS_FRAME();
    if (!hooked) THEFEED_HIDE_THIS_FRAME();
    // tells the capture this frame is the openpilot camera's, and which view by its colour (magenta both, cyan road,
    // yellow wide); the lens resampling blacks it out
    if (g_cfg.interleave)
      DRAW_RECT(0.0025f, 0.0045f, 0.005f, 0.009f, view == HOOK_ROAD ? 0 : 255, view == HOOK_BOTH ? 0 : 255, view == HOOK_WIDE ? 0 : 255, 255, FALSE);
  }
  // sounds are heard from the rendering camera, as the game sees it a frame late
  static bool lastOp = false;
  if (view >= 0 || lastOp) FREEZE_MICROPHONE();
  lastOp = view >= 0;
  // on the player's frames only, which keeps it out of the openpilot camera's
  if (connected && v && view < 0 && (g_top.hud || !g_top.on) && !g_free.on) DrawSpeed(now), DrawIndArrows(now);
  if (view < 0) DrawMarked(now);
  if (view < 0) DrawRecord(now);
  // the overlay key's "off" is for watching the drive: the flags and pins go too, until the key or a debug command; its
  // plan and route levels show those alone
  bool clear = (g_debug.keyOff && !g_debug.on) || (g_debug.on && g_debug.level != 3) || (g_shot.on && g_shot.lines);
  if (view < 0 && !clear) DrawPins();
  if (view < 0 && !clear) DrawFlags();
  if (view < 0) MarkNote(now);
  if (int presses = g_debugPresses.exchange(0)) {
    // the driver's plan alone, then with the route (P: the route made on the map page, CKD: its corridor), then all,
    // then the plan with the obstacle rays and what the driver made of them (DrawRays)
    static const char *const LEVELS[] = {"off", "plan", "plan and route", "full", "plan and rays"};
    DebugLevel((g_debug.level + presses) % 5);
    g_debug.kept = g_debug.level;
    std::ofstream(DebugLevelPath()) << g_debug.level;
    Log(std::string("debug ") + LEVELS[g_debug.level] + " (key)");
  }
  // never with the marker: openpilot's frames are the ones the capture finds the marker in, so these never reach them
  if (view < 0 && !(g_shot.on && g_shot.lines)) {
    double t0 = QpcSeconds();
    DrawDebug(now);
    double took = QpcSeconds() - t0;
    g_drawSum += took, g_drawMax = std::max(g_drawMax, took);
    DebugOverlay &d = g_debug;
    d.took += took, d.tookMax = std::max(d.tookMax, took), d.draws++;
    if (now - d.tookT >= 2.0) {
      d.drawMs = 1000 * d.took / std::max(d.draws, 1), d.drawMaxMs = 1000 * d.tookMax;
      d.took = d.tookMax = 0, d.draws = 0, d.tookT = now;
    }
  }
  TakeWaypoint(now);
  HideGpsDistance();
  UpdateMission(now);
  // a parked capture stops getting state once the player is out of the car: say why, once
  static bool parkLost = false;
  bool lost = g_parked && (IS_PED_DEAD_OR_DYING(ped, TRUE) || !v);
  if (lost && !parkLost)
    Log(std::string("park: player ") + (IS_PED_DEAD_OR_DYING(ped, TRUE) ? "dead" : "out of the car") + ", health " +
        std::to_string(GET_ENTITY_HEALTH(ped)) + ", car " + (g_veh.handle && DOES_ENTITY_EXIST(g_veh.handle) ? "exists" : "gone"));
  parkLost = lost;
  static bool wasDead = false;
  bool dead = IS_PED_DEAD_OR_DYING(ped, TRUE);
  if (dead && !wasDead) Log("player dead at " + Num(g_m.pos.x) + "," + Num(g_m.pos.y) + "," + Num(g_m.pos.z) + (g_safe ? ", safe on" : ""));
  wasDead = dead;
  // safe mode (the map driver testing on its own): no wanted level, as a police chase after a scrape with traffic
  // would end the test. Otherwise the game's own, given back when safe mode goes off. The player's invincibility is
  // held every frame with bullet and blast proofs: set once by the safe command, a prison tower's sniper still killed it
  static bool capped = false;
  bool cap = connected && g_safe;
  if (cap) {
    SET_MAX_WANTED_LEVEL(0);
    CLEAR_PLAYER_WANTED_LEVEL(PLAYER_ID());
    if (!g_free.on) {
      SET_ENTITY_INVINCIBLE(ped, TRUE), SET_PLAYER_INVINCIBLE(PLAYER_ID(), TRUE);
      SET_ENTITY_PROOFS(ped, TRUE, TRUE, TRUE, FALSE, TRUE, TRUE, FALSE, TRUE);
    }
  } else if (capped) {
    SET_MAX_WANTED_LEVEL(5);
    SET_ENTITY_PROOFS(ped, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE);
  }
  capped = cap;
  // up arrow, the default speed key, otherwise takes out the phone
  if (connected && v) DISABLE_CONTROL_ACTION(0, INPUT_PHONE, TRUE);

  ReadDriver(now);
  if (g_engagePresses.load() && !connected) g_engagePresses = 0;
  if (!connected) g_bridgeArrows = false;
  if (v) {
    UpdateIndicator();
    Measure(dt);
    Obstacles(now);  // each frame: a probe's result is only there to read for a frame or two, and the state is built less often
  }
  StepAi(ped, v, now);
  StepRecord(v, now);
  // the AI drives alone: openpilot's commands, even a stale one still arriving, wait until it's off
  if (v && !g_ai.on) ApplyControls(dt, now);
  StepHandsOff(ped, v, g_ctl.wasLive && !g_ai.on, now, dt);
  Publish(now, v != 0);
  // only the relay reads a message without frames; it also covers the capture starting up or stalled
  if (connected && g_framesCmd >= 0 && now - g_lastFrameAt.load() > 2 * STATE_EVERY && now >= g_nextState) {
    g_nextState = std::max(g_nextState + STATE_EVERY, now);
    SendState(now);
  }
}

extern "C" __declspec(dllexport) void CoreShutdown() {
  AiOff(PLAYER_PED_ID(), "shutdown");  // a task left running would keep driving under the reloaded core
  StepHandsOff(PLAYER_PED_ID(), 0, false, QpcSeconds(), 0.0f);
  ReleaseControls();
  FreeCamOff(QpcSeconds(), true);
  if (g_free.restoring) FREEZE_ENTITY_POSITION(g_free.restoring, FALSE);
  g_top.on = false;
  ReleaseTopCam();
  ReleaseCamera();
  povlook::Shutdown();
  RemoveLead();
  DespawnAll("shutdown");  // a reloaded core would not know them
  LampsReset();
  PlaySoundW(nullptr, nullptr, 0);  // its memory goes with this core
  KeepTraffic();
  if (g_noTraffic) TrafficSources(true);  // for a core that does not take it up; one that does sets them off again before a frame passes
  script_hook::Uninstall();
  ortho::Shutdown();
  g_gps.on = false;  // the route goes with this core; a reloaded one starts from gps_route in the ini
  ShowGpsRoute();
  if (g_gps.bigmap > 0) SET_BIGMAP_ACTIVE(FALSE, FALSE);
  ReleaseWaypoint(true);  // and gives the map its waypoint back
  if (g_hook == Hook::On) present_hook::Uninstall();
  g_capture.Stop();
  g_link.Stop();
  Log("shutdown");
}

extern "C" __declspec(dllexport) void CoreKey(DWORD key) {
  if (g_typing) return;
  // before the engage key: with Ctrl held, Insert is the test key alone
  if (static_cast<int>(key) == g_cfg.keyTest && (!g_cfg.keyTestCtrl || GetAsyncKeyState(VK_CONTROL) < 0)) g_testPresses++;
  else if (static_cast<int>(key) == g_cfg.keyReport && (!g_cfg.keyReportCtrl || GetAsyncKeyState(VK_CONTROL) < 0)) {  // before the mark key, likewise
    g_reportPresses++;
    if (!g_markPending && !g_markAsk) g_reportNote = true, g_markAsk++;  // then a note for it, unless a box is already coming
  }
  else if (static_cast<int>(key) == g_cfg.keyMode && (!g_cfg.keyModeCtrl || GetAsyncKeyState(VK_CONTROL) < 0)) g_modePresses++;  // before the traffic key, likewise
  else if (static_cast<int>(key) == g_cfg.keyEngage) (g_aiOn ? g_aiAbortPresses : g_engagePresses)++;
  else if (static_cast<int>(key) == g_cfg.keyLeft) PressArrow(false);
  else if (static_cast<int>(key) == g_cfg.keyRight) PressArrow(true);
  else if (static_cast<int>(key) == g_cfg.keyDebug) g_debugPresses++;
  else if (static_cast<int>(key) == g_cfg.keyMark) g_markAsk++;
  else if (static_cast<int>(key) == g_cfg.keyRecord) g_recPresses++;
  else if (static_cast<int>(key) == g_cfg.keyRules) g_rulesPresses++;
  else if (static_cast<int>(key) == g_cfg.keyTraffic) g_trafficPresses++;
  else if (key == VK_F6) g_freeToggles++;
  else if (key == VK_BACK) g_freeOffs++;  // these four count only while the free camera is on
  else if (key == 'T') g_freeLands++;
  else if (key == VK_OEM_PLUS || key == VK_ADD) g_freeSpeedSteps++;
  else if (key == VK_OEM_MINUS || key == VK_SUBTRACT) g_freeSpeedSteps--;
}
