// The game script natives the plugin uses (hashes and names from alloc8or/gta5-nativedb-data).
#pragma once
#include "shv.h"

namespace nat {
using shv::Invoke;
using shv::Vector3;
using Entity = int;
using Ped = int;
using Vehicle = int;
using Cam = int;
using Hash = uint32_t;
using BOOL = int;

// player and entities
inline Ped PLAYER_PED_ID() { return Invoke<Ped>(0xD80958FC74E988A6); }
inline int PLAYER_ID() { return Invoke<int>(0x4F8644AF03D0E0D6); }
inline BOOL IS_PED_IN_ANY_VEHICLE(Ped p, BOOL atGetIn) { return Invoke<BOOL>(0x997ABD671D25CA0B, p, atGetIn); }
inline BOOL IS_PED_HUMAN(Ped p) { return Invoke<BOOL>(0xB980061DA992779D, p); }
inline Vehicle GET_VEHICLE_PED_IS_IN(Ped p, BOOL includeEntering) { return Invoke<Vehicle>(0x9A9112A0FE9A4713, p, includeEntering); }
inline BOOL DOES_ENTITY_EXIST(Entity e) { return Invoke<BOOL>(0x7239B21A38F536BA, e); }
inline Vector3 GET_ENTITY_COORDS(Entity e, BOOL alive) { return Invoke<Vector3>(0x3FEF770D40960D5A, e, alive); }
inline Vector3 GET_ENTITY_ROTATION(Entity e, int order) { return Invoke<Vector3>(0xAFBD61CC738D9EB9, e, order); }
inline Vector3 GET_ENTITY_SPEED_VECTOR(Entity e, BOOL relative) { return Invoke<Vector3>(0x9A8D700A51CB7B0D, e, relative); }
inline Vector3 GET_ENTITY_VELOCITY(Entity e) { return Invoke<Vector3>(0x4805D2B1D8CF94A9, e); }
inline Vector3 GET_ENTITY_ROTATION_VELOCITY(Entity e) { return Invoke<Vector3>(0x213B91045D09B983, e); }
inline float GET_ENTITY_HEADING(Entity e) { return Invoke<float>(0xE83D4F9BA2A38914, e); }
inline Hash GET_ENTITY_MODEL(Entity e) { return Invoke<Hash>(0x9F47B058362C84B5, e); }
inline void GET_MODEL_DIMENSIONS(Hash model, Vector3 *mn, Vector3 *mx) { Invoke(0x03E8D3D5F549087A, model, mn, mx); }
inline int GET_ENTITY_BONE_INDEX_BY_NAME(Entity e, const char *bone) { return Invoke<int>(0xFB71170B7E76ACBA, e, bone); }
inline Vector3 GET_WORLD_POSITION_OF_ENTITY_BONE(Entity e, int bone) { return Invoke<Vector3>(0x44A8FCB8ED227738, e, bone); }
inline Vector3 GET_ENTITY_BONE_OBJECT_ROTATION(Entity e, int bone) { return Invoke<Vector3>(0xBD8D32550E5CEBFE, e, bone); }
inline Vector3 GET_OFFSET_FROM_ENTITY_GIVEN_WORLD_COORDS(Entity e, float x, float y, float z) { return Invoke<Vector3>(0x2274BC1C4885E333, e, x, y, z); }
inline Vector3 GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(Entity e, float x, float y, float z) { return Invoke<Vector3>(0x1899F328B0E12848, e, x, y, z); }
inline void DELETE_VEHICLE(Vehicle *v) { Invoke(0xEA386986E786A54F, v); }
inline Vehicle GET_CLOSEST_VEHICLE(float x, float y, float z, float radius, Hash model, int flags) { return Invoke<Vehicle>(0xF73EB622C4F1689B, x, y, z, radius, model, flags); }
inline void DELETE_PED(Ped *p) { Invoke(0x9614299DCB53E54B, p); }
inline Ped CREATE_RANDOM_PED_AS_DRIVER(Vehicle v, BOOL returnHandle) { return Invoke<Ped>(0x9B62392B474F44A0, v, returnHandle); }
inline void SET_BLOCKING_OF_NON_TEMPORARY_EVENTS(Ped p, BOOL on) { Invoke(0x9F8AA94D6D97DBF4, p, on); }
inline void TASK_VEHICLE_DRIVE_WANDER(Ped p, Vehicle v, float speed, int style) { Invoke(0x480142959D337D00, p, v, speed, style); }
inline void TASK_VEHICLE_DRIVE_TO_COORD(Ped p, Vehicle v, float x, float y, float z, float speed, int p6, Hash model, int style, float stopRange, float straightLine) {
  Invoke(0xE2A2AA2F659D77A7, p, v, x, y, z, speed, p6, model, style, stopRange, straightLine);
}
inline void TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE(Ped p, Vehicle v, float x, float y, float z, float speed, int style, float stopRange) {
  Invoke(0x158BB33F920D360C, p, v, x, y, z, speed, style, stopRange);
}
inline void SET_DRIVE_TASK_DRIVING_STYLE(Ped p, int style) { Invoke(0xDACE1BE37D88AF67, p, style); }
inline void SET_DRIVE_TASK_MAX_CRUISE_SPEED(Ped p, float speed, BOOL updateBaseTask) { Invoke(0x404A5AA9B9F0B746, p, speed, updateBaseTask); }
inline void SET_DRIVER_ABILITY(Ped p, float ability) { Invoke(0xB195FFA8042FC5C3, p, ability); }
inline void SET_DRIVER_AGGRESSIVENESS(Ped p, float aggressiveness) { Invoke(0xA731F608CA104E3C, p, aggressiveness); }
inline void SET_PED_KEEP_TASK(Ped p, BOOL on) { Invoke(0x971D38760FBC02EF, p, on); }
inline void CLEAR_PED_TASKS(Ped p) { Invoke(0xE1EF3C1216AFF2CD, p); }
inline void REQUEST_ANIM_DICT(const char *dict) { Invoke(0xD3BD40951412FEF6, dict); }
inline BOOL HAS_ANIM_DICT_LOADED(const char *dict) { return Invoke<BOOL>(0xD031A9162D01088C, dict); }
// flag: 1 looping + 16 upper body only + 32 secondary (beside the ped's task, not in place of it)
inline void TASK_PLAY_ANIM(Ped p, const char *dict, const char *clip, float blendIn, float blendOut, int ms, int flag, float rate, BOOL lockX, BOOL lockY, BOOL lockZ) {
  Invoke(0xEA47FE3719165B94, p, dict, clip, blendIn, blendOut, ms, flag, rate, lockX, lockY, lockZ);
}
// low/mid/high: three ScriptedAnim priority slots (22 script slots of 8 bytes each), see HandsOff in core.cpp
inline void TASK_SCRIPTED_ANIMATION(Ped p, void *low, void *mid, void *high, float blendIn, float blendOut) { Invoke(0x126EF75F1E17ABE5, p, low, mid, high, blendIn, blendOut); }
// priority: which of a scripted animation's three slots (0 low, 1 mid, 2 high); secondary: one played beside the ped's task
inline Hash GET_SELECTED_PED_WEAPON(Ped p) { return Invoke<Hash>(0x0A6DB4965674D243, p); }
constexpr Hash WEAPON_UNARMED = 0xA2719263;
inline void SET_ANIM_WEIGHT(Entity e, float weight, int priority, int index, BOOL secondary) { Invoke(0x207F1A47C0342F48, e, weight, priority, index, secondary); }
inline void STOP_ANIM_TASK(Entity e, const char *dict, const char *clip, float blendDelta) { Invoke(0x97FF36A1D40EA00A, e, dict, clip, blendDelta); }
inline BOOL IS_ENTITY_PLAYING_ANIM(Entity e, const char *dict, const char *clip, int taskFlag) { return Invoke<BOOL>(0x1F0B79228E461EC9, e, dict, clip, taskFlag); }
inline void SET_PED_CAN_ARM_IK(Ped p, BOOL on) { Invoke(0x6C3B4D6D13B4C841, p, on); }
inline BOOL IS_CONTROL_PRESSED(int pad, int control) { return Invoke<BOOL>(0xF3A21BCD95725A4A, pad, control); }
inline BOOL IS_PED_DOING_DRIVEBY(Ped p) { return Invoke<BOOL>(0xB2C086CC1BF8F2BF, p); }
inline BOOL IS_THIS_MODEL_A_BIKE(Hash m) { return Invoke<BOOL>(0xB50C0B0CEDC6CE84, m); }
inline BOOL IS_THIS_MODEL_A_QUADBIKE(Hash m) { return Invoke<BOOL>(0x39DAC362EE65FA28, m); }
// taskHash: GET_HASH_KEY("SCRIPT_TASK_<name>"); 0 waiting to start, 1 running, 7 finished or never given
inline int GET_SCRIPT_TASK_STATUS(Ped p, Hash taskHash) { return Invoke<int>(0x77F1BEB8863288D5, p, taskHash); }
inline Ped GET_PED_IN_VEHICLE_SEAT(Vehicle v, int seat, BOOL p2) { return Invoke<Ped>(0xBB40DD2270B65366, v, seat, p2); }
// flags: 2 vehicles; result 2 when ready
inline int START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE(float x1, float y1, float z1, float x2, float y2, float z2, int flags, Entity ignore, int p8) {
  return Invoke<int>(0x377906D8A31E5586, x1, y1, z1, x2, y2, z2, flags, ignore, p8);
}
// asynchronous: its result a frame or more later; flags: 1 the map's collision, 2 vehicles, 16 objects
inline int START_SHAPE_TEST_LOS_PROBE(float x1, float y1, float z1, float x2, float y2, float z2, int flags, Entity ignore, int p8) {
  return Invoke<int>(0x7EE9F5D83DD4F90E, x1, y1, z1, x2, y2, z2, flags, ignore, p8);
}
// a line with a radius (a capsule swept from one point to the other), asynchronous like the line
inline int START_SHAPE_TEST_CAPSULE(float x1, float y1, float z1, float x2, float y2, float z2, float radius, int flags, Entity ignore, int p9) {
  return Invoke<int>(0x28579D1B8F8AAC80, x1, y1, z1, x2, y2, z2, radius, flags, ignore, p9);
}
// 0 no such test, 1 not ready, 2 ready (read once)
inline int GET_SHAPE_TEST_RESULT(int handle, BOOL *hit, Vector3 *end, Vector3 *normal, Entity *entity) {
  return Invoke<int>(0x3D87450E15D98694, handle, hit, end, normal, entity);
}
inline void SET_VEHICLE_MAX_SPEED(Vehicle v, float speed) { Invoke(0xBAA045B4E42F3C06, v, speed); }
inline float GET_ENTITY_SPEED(Entity e) { return Invoke<float>(0xD5037BA82E12416F, e); }
// arrays of 8-byte slots: the capacity first, then a handle every other slot from index 2
inline int GET_PED_NEARBY_VEHICLES(Ped p, int *slots) { return Invoke<int>(0xCFF869CBFA210D82, p, slots); }
inline int GET_PED_NEARBY_PEDS(Ped p, int *slots, int ignoreType) { return Invoke<int>(0x23F8F5FC7E8C4A6B, p, slots, ignoreType); }
inline BOOL IS_PED_DEAD_OR_DYING(Ped p, BOOL melee) { return Invoke<BOOL>(0x3317DEDB88C95038, p, melee); }
// for AI drivers: waiting at a red light, or queued behind one
inline BOOL IS_VEHICLE_STOPPED_AT_TRAFFIC_LIGHTS(Vehicle v) { return Invoke<BOOL>(0x2959F696AE390A99, v); }
inline void SET_DRIVE_TASK_CRUISE_SPEED(Ped p, float speed) { Invoke(0x5C9B84BD7D31D908, p, speed); }
inline void SET_ENTITY_COORDS(Entity e, float x, float y, float z, BOOL xa, BOOL ya, BOOL za, BOOL clear) { Invoke(0x06843DA7060A026B, e, x, y, z, xa, ya, za, clear); }
inline void SET_ENTITY_HEADING(Entity e, float h) { Invoke(0x8E2530AA8ADA980E, e, h); }
inline void SET_ENTITY_AS_MISSION_ENTITY(Entity e, BOOL a, BOOL b) { Invoke(0xAD738C3085FE7E11, e, a, b); }
inline void FREEZE_ENTITY_POSITION(Entity e, BOOL t) { Invoke(0x428CA6DBD1094446, e, t); }
inline void SET_ENTITY_VISIBLE(Entity e, BOOL on, BOOL unk) { Invoke(0xEA1C610A04DB6BBB, e, on, unk); }
inline void SET_ENTITY_COLLISION(Entity e, BOOL on, BOOL keepPhysics) { Invoke(0x1A9205C1B9EE827F, e, on, keepPhysics); }
// dynamic: the object has physics, so a car can push it
inline Entity CREATE_OBJECT(Hash m, float x, float y, float z, BOOL net, BOOL scriptHost, BOOL dynamic) { return Invoke<Entity>(0x509D5878EB39E842, m, x, y, z, net, scriptHost, dynamic); }
inline void DELETE_OBJECT(Entity *o) { Invoke(0x539E0AE3E6634B9F, o); }
inline BOOL PLACE_OBJECT_ON_GROUND_PROPERLY(Entity o) { return Invoke<BOOL>(0x58A850EAEE20FAA3, o); }
inline void SET_ENTITY_AS_NO_LONGER_NEEDED(Entity *e) { Invoke(0xB736A491E64A32CF, e); }
// a traffic light's drawn colour (0 green, 1 red, 2 amber, 3 the game's own again); the traffic is not told
inline void SET_ENTITY_TRAFFICLIGHT_OVERRIDE(Entity e, int state) { Invoke(0x57C5DB656185EAC4, e, state); }
// 1 unlocked, 2 locked
inline void SET_VEHICLE_DOORS_LOCKED(Vehicle v, int state) { Invoke(0xB664292EAECF7FA6, v, state); }

// objects and doors (gates, barrier arms). A door's hash is the one a script registered it under (ADD_DOOR_TO_SYSTEM)
inline BOOL IS_ENTITY_STATIC(Entity e) { return Invoke<BOOL>(0x1218E6886D3D8327, e); }
inline BOOL DOES_ENTITY_HAVE_PHYSICS(Entity e) { return Invoke<BOOL>(0xDA95EA3317CC5064, e); }
inline BOOL IS_ENTITY_A_MISSION_ENTITY(Entity e) { return Invoke<BOOL>(0x0A7B270912999B3C, e); }
inline BOOL IS_ENTITY_ATTACHED(Entity e) { return Invoke<BOOL>(0xB346476EF1A64897, e); }
inline Entity GET_ENTITY_ATTACHED_TO(Entity e) { return Invoke<Entity>(0x48C2BED9180FE123, e); }
inline BOOL IS_ENTITY_VISIBLE(Entity e) { return Invoke<BOOL>(0x47D6F43D77935C75, e); }
inline BOOL GET_ENTITY_COLLISION_DISABLED(Entity e) { return Invoke<BOOL>(0xCCF1E97BEFDAE480, e); }
inline BOOL GET_MISSION_FLAG() { return Invoke<BOOL>(0xA33CDCCDA663159E); }
// searches 0.5 m round the place; the hash is written to an 8-byte slot
inline BOOL DOOR_SYSTEM_FIND_EXISTING_DOOR(float x, float y, float z, Hash model, uint64_t *door) { return Invoke<BOOL>(0x589F80B325CC82C5, x, y, z, model, door); }
inline BOOL IS_DOOR_REGISTERED_WITH_SYSTEM(Hash door) { return Invoke<BOOL>(0xC153C43EA202C8C1, door); }
inline float DOOR_SYSTEM_GET_OPEN_RATIO(Hash door) { return Invoke<float>(0x65499865FCA6E5EC, door); }
inline int DOOR_SYSTEM_GET_DOOR_STATE(Hash door) { return Invoke<int>(0x160AA1B32F6139B8, door); }
inline int DOOR_SYSTEM_GET_DOOR_PENDING_STATE(Hash door) { return Invoke<int>(0x4BC2854478F3A749, door); }
inline float DOOR_SYSTEM_GET_AUTOMATIC_DISTANCE(Hash door) { return Invoke<float>(0xE851471AEFC3374F, door); }
// the nearest door object of the model, registered or not
inline void GET_STATE_OF_CLOSEST_DOOR_OF_TYPE(Hash model, float x, float y, float z, uint64_t *locked, float *open) { Invoke(0xEDC1A5B84AEF33FF, model, x, y, z, locked, open); }

// vehicles
inline Hash GET_HASH_KEY(const char *s) { return Invoke<Hash>(0xD24D37CC275948CC, s); }
// street hashes are written to 8-byte slots
inline void GET_STREET_NAME_AT_COORD(float x, float y, float z, uint64_t *street, uint64_t *crossing) { Invoke(0x2EB41072B4C1E4C0, x, y, z, street, crossing); }
inline const char *GET_STREET_NAME_FROM_HASH_KEY(Hash h) { return Invoke<const char *>(0xD0EF8A959B8A4CB9, h); }
inline void REQUEST_MODEL(Hash m) { Invoke(0x963D27A58DF860AC, m); }
inline BOOL HAS_MODEL_LOADED(Hash m) { return Invoke<BOOL>(0x98A4EB5D89A0C952, m); }
inline void SET_MODEL_AS_NO_LONGER_NEEDED(Hash m) { Invoke(0xE532F5D78798DAAB, m); }
inline Vehicle CREATE_VEHICLE(Hash m, float x, float y, float z, float heading, BOOL net, BOOL host, BOOL p7) { return Invoke<Vehicle>(0xAF35D0D2583051B0, m, x, y, z, heading, net, host, p7); }
inline void SET_PED_INTO_VEHICLE(Ped p, Vehicle v, int seat) { Invoke(0xF75B0D629E1C063D, p, v, seat); }
inline BOOL SET_VEHICLE_ON_GROUND_PROPERLY(Vehicle v, float p1) { return Invoke<BOOL>(0x49733E92263139D1, v, p1); }
inline void SET_VEHICLE_ENGINE_ON(Vehicle v, BOOL on, BOOL instantly, BOOL noAutoStart) { Invoke(0x2497C4717C8B881E, v, on, instantly, noAutoStart); }
inline void SET_VEHICLE_HANDBRAKE(Vehicle v, BOOL on) { Invoke(0x684785568EF26A22, v, on); }
// for one frame: called each frame the lights are to be lit
inline void SET_VEHICLE_BRAKE_LIGHTS(Vehicle v, BOOL on) { Invoke(0x92B35082E0B42F66, v, on); }
inline void SET_VEHICLE_INDICATOR_LIGHTS(Vehicle v, int turnSignal, BOOL on) { Invoke(0xB5D45264751B7DF0, v, turnSignal, on); }
// holds the steering at a fraction of full lock (left positive) for this frame
inline void SET_VEHICLE_STEER_BIAS(Vehicle v, float bias) { Invoke(0x42A8EC77D5150CBE, v, bias); }
inline void SET_VEHICLE_FIXED(Vehicle v) { Invoke(0x115722B1B9C14C1C, v); }
inline void SET_ENTITY_INVINCIBLE(Entity e, BOOL on) { Invoke(0x3882114BDE571AD4, e, on); }
inline void SET_ENTITY_PROOFS(Entity e, BOOL bullet, BOOL fire, BOOL explosion, BOOL collision, BOOL melee, BOOL steam, BOOL p7, BOOL drown) {
  Invoke(0xFAEE099C6F890BB8, e, bullet, fire, explosion, collision, melee, steam, p7, drown);
}
inline void SET_VEHICLE_CAN_BE_VISIBLY_DAMAGED(Vehicle v, BOOL on) { Invoke(0x4C7028F78FFD3681, v, on); }
inline void SET_VEHICLE_CAN_BREAK(Vehicle v, BOOL on) { Invoke(0xC5F0A8EBD3F361CE, v, on); }
inline void SET_VEHICLE_TYRES_CAN_BURST(Vehicle v, BOOL on) { Invoke(0xEB9DC3C7D8596C46, v, on); }
inline void SET_VEHICLE_WHEELS_CAN_BREAK(Vehicle v, BOOL on) { Invoke(0x29B18B4FD460CA8F, v, on); }
inline void SET_VEHICLE_ENGINE_CAN_DEGRADE(Vehicle v, BOOL on) { Invoke(0x983765856F2564F9, v, on); }
inline BOOL HAS_ENTITY_COLLIDED_WITH_ANYTHING(Entity e) { return Invoke<BOOL>(0x8BAD02F0368D9E14, e); }
inline BOOL IS_VEHICLE_ON_ALL_WHEELS(Vehicle v) { return Invoke<BOOL>(0xB104CD1BABF302E2, v); }
inline float GET_VEHICLE_BODY_HEALTH(Vehicle v) { return Invoke<float>(0xF271147EB7B40F12, v); }
inline void SET_VEHICLE_MOD_KIT(Vehicle v, int kit) { Invoke(0x1F2AA07F00B3217A, v, kit); }
// a mod shop part: modType's slot (10 roof, ...), modIndex into the kit's parts for it; -1 from GET_VEHICLE_MOD is stock
inline void SET_VEHICLE_MOD(Vehicle v, int modType, int modIndex, BOOL customTires) { Invoke(0x6AF0636DDEDCB6DD, v, modType, modIndex, customTires); }
inline void REMOVE_VEHICLE_MOD(Vehicle v, int modType) { Invoke(0x92D619E420858204, v, modType); }
inline int GET_VEHICLE_MOD(Vehicle v, int modType) { return Invoke<int>(0x772960298DA26FDB, v, modType); }
inline int GET_NUM_VEHICLE_MODS(Vehicle v, int modType) { return Invoke<int>(0xE38E9162A2500646, v, modType); }
// paintType: 0 normal, 1 metallic, 2 pearl, 3 matte, 4 metal, 5 chrome
inline void SET_VEHICLE_MOD_COLOR_1(Vehicle v, int paintType, int color, int pearl) { Invoke(0x43FEB945EE7F85B8, v, paintType, color, pearl); }
inline void SET_VEHICLE_MOD_COLOR_2(Vehicle v, int paintType, int color) { Invoke(0x816562BADFDEC83E, v, paintType, color); }
inline void SET_VEHICLE_CUSTOM_PRIMARY_COLOUR(Vehicle v, int r, int g, int b) { Invoke(0x7141766F91D15BEA, v, r, g, b); }
// interior trim and dashboard, as palette indices (0 metallic black, 12 matte black, 111 white)
inline void SET_VEHICLE_EXTRA_COLOUR_5(Vehicle v, int color) { Invoke(0xF40DD601A65F7F19, v, color); }
inline void SET_VEHICLE_EXTRA_COLOUR_6(Vehicle v, int color) { Invoke(0x6089CDF6A57F326C, v, color); }
// a model's switchable parts (extra_1..extra_14 bones); disable TRUE turns one off
inline void SET_VEHICLE_EXTRA(Vehicle v, int extraId, BOOL disable) { Invoke(0x7EE3A3C5E4A40CC9, v, extraId, disable); }
inline BOOL DOES_EXTRA_EXIST(Vehicle v, int extraId) { return Invoke<BOOL>(0x1262D55792428154, v, extraId); }
inline BOOL IS_VEHICLE_EXTRA_TURNED_ON(Vehicle v, int extraId) { return Invoke<BOOL>(0xD2E6822DBFD6C8BD, v, extraId); }
// FALSE turns the car's radio off and keeps it off (mission scores aren't radio, so they still play)
inline void SET_VEHICLE_RADIO_ENABLED(Vehicle v, BOOL on) { Invoke(0x3B988190C0AA6C0B, v, on); }
inline void SET_VEHICLE_CUSTOM_SECONDARY_COLOUR(Vehicle v, int r, int g, int b) { Invoke(0x36CED73BFED89754, v, r, g, b); }
inline void SET_VEHICLE_FORWARD_SPEED(Vehicle v, float s) { Invoke(0xAB54A438726D25D5, v, s); }
// palette indices (DurtyFree's vehicleColors.json): primary and secondary, then pearlescent and wheel
inline void SET_VEHICLE_COLOURS(Vehicle v, int primary, int secondary) { Invoke(0x4F1D4BE3A7F24601, v, primary, secondary); }
inline void GET_VEHICLE_COLOURS(Vehicle v, uint64_t *primary, uint64_t *secondary) { Invoke(0xA19435F193E081AC, v, primary, secondary); }
inline void SET_VEHICLE_EXTRA_COLOURS(Vehicle v, int pearl, int wheel) { Invoke(0x2036F561ADD12E33, v, pearl, wheel); }
inline void GET_VEHICLE_EXTRA_COLOURS(Vehicle v, uint64_t *pearl, uint64_t *wheel) { Invoke(0x3BC4245933A166F7, v, pearl, wheel); }
inline void CLEAR_VEHICLE_CUSTOM_PRIMARY_COLOUR(Vehicle v) { Invoke(0x55E1D2758F34E437, v); }
inline void CLEAR_VEHICLE_CUSTOM_SECONDARY_COLOUR(Vehicle v) { Invoke(0x5FFBDEEC3E8E2009, v); }
inline void SET_VEHICLE_DIRT_LEVEL(Vehicle v, float dirt) { Invoke(0x79D3B596FE44EE8B, v, dirt); }  // 0-15
inline float GET_VEHICLE_DIRT_LEVEL(Vehicle v) { return Invoke<float>(0x8F17BC8BA08DA62B, v); }
inline BOOL IS_MODEL_IN_CDIMAGE(Hash m) { return Invoke<BOOL>(0x35B9E0803292B641, m); }
inline BOOL IS_MODEL_A_VEHICLE(Hash m) { return Invoke<BOOL>(0x19AAC8F07BFEC53E, m); }
inline const char *GET_DISPLAY_NAME_FROM_VEHICLE_MODEL(Hash m) { return Invoke<const char *>(0xB215AAC32D25D019, m); }
inline void SET_VEHICLE_HAS_BEEN_OWNED_BY_PLAYER(Vehicle v, BOOL owned) { Invoke(0x2B5F9D2AF1F1722D, v, owned); }

// world and paths
inline BOOL LOAD_ALL_PATH_NODES(BOOL all) { return Invoke<BOOL>(0xC2AB6BFE34E92F8B, all); }
inline void REQUEST_COLLISION_AT_COORD(float x, float y, float z) { Invoke(0x07503F7948F491A7, x, y, z); }
inline BOOL GET_CLOSEST_VEHICLE_NODE_WITH_HEADING(float x, float y, float z, Vector3 *pos, float *heading, int nodeType, float p6, float p7) {
  return Invoke<BOOL>(0xFF071FB798B803B0, x, y, z, pos, heading, nodeType, p6, p7);
}
inline BOOL GET_NTH_CLOSEST_VEHICLE_NODE_WITH_HEADING(float x, float y, float z, int n, Vector3 *pos, float *heading, int *lanes, int flags, float p8, float p9) {
  return Invoke<BOOL>(0x80CA6A8B6C094CC4, x, y, z, n, pos, heading, lanes, flags, p8, p9);
}
// the road nearest a point, between path nodes a and b, with its lanes towards each and the median's width
inline BOOL GET_CLOSEST_ROAD(float x, float y, float z, float p3, int p4, Vector3 *a, Vector3 *b, int *lanesToA, int *lanesToB, float *median, BOOL major) {
  return Invoke<BOOL>(0x132F52BBA570FE92, x, y, z, p3, p4, a, b, lanesToA, lanesToB, median, major);
}
inline BOOL GET_GROUND_Z_FOR_3D_COORD(float x, float y, float z, float *groundZ, BOOL ignoreWater, BOOL p5) {
  return Invoke<BOOL>(0xC906A7DAB05C8D2B, x, y, z, groundZ, ignoreWater, p5);
}
inline void SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(float m) { Invoke(0x245A6883D966D537, m); }
inline void SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(float m) { Invoke(0xB3B3359379FE77D3, m); }
inline void SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(float m) { Invoke(0xEAE6DCC7EEE3DB1D, m); }
inline void SET_PED_DENSITY_MULTIPLIER_THIS_FRAME(float m) { Invoke(0x95E3D6257B166CF2, m); }
inline void SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME(float a, float b) { Invoke(0x7A556143A1C03898, a, b); }
// the other sources of traffic, held until set again: generators place cars (parked ones and ones that pull out),
// scenarios put drivers and trucks at their points; the budget is 0 (none) to 3 (the game's)
inline void SET_ALL_VEHICLE_GENERATORS_ACTIVE_IN_AREA(float x1, float y1, float z1, float x2, float y2, float z2, BOOL on, BOOL p7) {
  Invoke(0xC12321827687FE4D, x1, y1, z1, x2, y2, z2, on, p7);
}
inline void SET_ALL_VEHICLE_GENERATORS_ACTIVE() { Invoke(0x34AD89078831A4BC); }
inline void SET_ALL_LOW_PRIORITY_VEHICLE_GENERATORS_ACTIVE(BOOL on) { Invoke(0x608207E7A8FB787C, on); }
inline void SET_SCENARIO_TYPE_ENABLED(const char *type, BOOL on) { Invoke(0xEB47EC4E34FB7EE1, type, on); }
inline void RESET_SCENARIO_TYPES_ENABLED() { Invoke(0x0D40EE2A7F2B2D6D); }
inline void SET_GARBAGE_TRUCKS(BOOL on) { Invoke(0x2AFD795EEAC8D30D, on); }
inline void SET_RANDOM_BOATS(BOOL on) { Invoke(0x84436EC293B1415F, on); }
inline void SET_CREATE_RANDOM_COPS(BOOL on) { Invoke(0x102E68B2024D536D, on); }
inline void SET_CREATE_RANDOM_COPS_NOT_ON_SCENARIOS(BOOL on) { Invoke(0x8A4986851C4EF6E7, on); }
inline void SET_CREATE_RANDOM_COPS_ON_SCENARIOS(BOOL on) { Invoke(0x444CB7D7DBE6973D, on); }
inline void SET_VEHICLE_POPULATION_BUDGET(int budget) { Invoke(0xCB9E1EB3BE2AF4E9, budget); }
// ePopulationType: 1-5 the game's own (2 parked), 6 permanent (the player's), 7 mission (script-made, ours too)
inline int GET_ENTITY_POPULATION_TYPE(Entity e) { return Invoke<int>(0xF6F5161F4534EDFF, e); }
inline int GET_ENTITY_HEALTH(Entity e) { return Invoke<int>(0xEEF059FAD016D209, e); }
inline BOOL IS_ENTITY_ON_SCREEN(Entity e) { return Invoke<BOOL>(0xE659E47AF827484B, e); }
inline BOOL IS_PED_A_PLAYER(Ped p) { return Invoke<BOOL>(0x12534C348C6CB68B, p); }
inline int GET_VEHICLE_MAX_NUMBER_OF_PASSENGERS(Vehicle v) { return Invoke<int>(0xA7C4F2C6E744A550, v); }
inline BOOL IS_THIS_MODEL_A_TRAIN(Hash m) { return Invoke<BOOL>(0xAB935175B22E822B, m); }
inline void SET_CLOCK_TIME(int h, int m, int s) { Invoke(0x47C3B5848C3E45D8, h, m, s); }
inline void SET_WEATHER_TYPE_NOW_PERSIST(const char *w) { Invoke(0xED712CA327900C8A, w); }
inline void SET_OVERRIDE_WEATHER(const char *w) { Invoke(0xA43D5C6FE51ADBEF, w); }
inline void PAUSE_CLOCK(BOOL toggle) { Invoke(0x4055E40BD2DBEC1D, toggle); }
inline void CASCADE_SHADOWS_INIT_SESSION() { Invoke(0x03FC694AE06C5A20); }
inline void CASCADE_SHADOWS_SET_CASCADE_BOUNDS_SCALE(float s) { Invoke(0x5F0F3F56635809EF, s); }
inline void CASCADE_SHADOWS_SET_SHADOW_SAMPLE_TYPE(const char *t) { Invoke(0xB11D94BC55F41932, t); }
inline void CASCADE_SHADOWS_CLEAR_SHADOW_SAMPLE_TYPE() { Invoke(0x27CB772218215325); }
inline void CASCADE_SHADOWS_SET_AIRCRAFT_MODE(BOOL on) { Invoke(0x6DDBF9DFFC4AC080, on); }
inline void CASCADE_SHADOWS_SET_DYNAMIC_DEPTH_MODE(BOOL on) { Invoke(0xD39D13C9FEBF0511, on); }
inline void CASCADE_SHADOWS_SET_DYNAMIC_DEPTH_VALUE(float v) { Invoke(0x02AC28F3A01FA04A, v); }
inline void CASCADE_SHADOWS_ENABLE_ENTITY_TRACKER(BOOL on) { Invoke(0x80ECBC0C856D3B0B, on); }
inline void SET_TIMECYCLE_MODIFIER(const char *name) { Invoke(0x2C933ABF17A1DF41, name); }
inline void SET_TIMECYCLE_MODIFIER_STRENGTH(float s) { Invoke(0x82E7FFCD5B2326B3, s); }
inline void CLEAR_TIMECYCLE_MODIFIER() { Invoke(0x0F07E7745A236711); }
inline int GET_CLOCK_HOURS() { return Invoke<int>(0x25223CA6B4D20B7F); }
inline int GET_CLOCK_MINUTES() { return Invoke<int>(0x13D2B8ADD79640F2); }
inline int GET_CLOCK_SECONDS() { return Invoke<int>(0x494E97C2EF27C470); }
inline int GET_CLOCK_DAY_OF_MONTH() { return Invoke<int>(0x3D10BC92A4DB1D35); }
inline int GET_CLOCK_MONTH() { return Invoke<int>(0xBBC72712E80257A1); }
inline int GET_CLOCK_YEAR() { return Invoke<int>(0x961777E64BDAF717); }
inline void SET_WEATHER_TYPE_OVERTIME_PERSIST(const char *w, float secs) { Invoke(0xFB5045B7C42B75BF, w, secs); }
inline void CLEAR_OVERRIDE_WEATHER() { Invoke(0x338D2E3477711050); }
inline void CLEAR_WEATHER_TYPE_PERSIST() { Invoke(0xCCC39339BEF76CF5); }
// the weather blending from type 1 to type 2; hashes and the float are written to 8-byte slots
inline void GET_CURR_WEATHER_STATE(uint64_t *from, uint64_t *to, uint64_t *mix) { Invoke(0xF3BBE884A14BB413, from, to, mix); }
// rain and puddles, 0-1 (above 0.5 only puddles form faster); -1 goes back to the weather's own
inline void SET_RAIN(float level) { Invoke(0x643E26EA6E024D92, level); }
inline float GET_RAIN_LEVEL() { return Invoke<float>(0x96695E368AD855F3); }
inline void SET_MAX_WANTED_LEVEL(int lvl) { Invoke(0xAA5F02DB48D704B9, lvl); }
inline void CLEAR_PLAYER_WANTED_LEVEL(int player) { Invoke(0xB302540597885499, player); }
inline BOOL IS_PAUSE_MENU_ACTIVE() { return Invoke<BOOL>(0xB0034A223497FFCB); }
inline float GET_FRAME_TIME() { return Invoke<float>(0x15C40837039FFAF7); }
inline int GET_GAME_TIMER() { return Invoke<int>(0x9CD27B0045628463); }
inline int GET_NETWORK_TIME() { return Invoke<int>(0x7A5487FE9FAA6B48); }
inline int GET_NETWORK_TIME_ACCURATE() { return Invoke<int>(0x89023FBBF9200E9F); }
inline BOOL HAS_NETWORK_TIME_STARTED() { return Invoke<BOOL>(0x46718ACEEDEAFC84); }
inline int GET_REAL_WORLD_TIME() { return Invoke<int>(0x3F60413F5DF65748); }
inline int GET_FRAME_COUNT() { return Invoke<int>(0xFC8202EFC642E6F2); }

// GPS
inline BOOL IS_WAYPOINT_ACTIVE() { return Invoke<BOOL>(0x1DD1F58F493F1DA5); }
inline int GET_WAYPOINT_BLIP_ENUM_ID() { return Invoke<int>(0x186E5D252FA50E7D); }
inline int GET_FIRST_BLIP_INFO_ID(int sprite) { return Invoke<int>(0x1BEDE233E6CD2A1F, sprite); }
inline int GET_NEXT_BLIP_INFO_ID(int sprite) { return Invoke<int>(0x14F96AA50D6FBEA7, sprite); }
inline Vector3 GET_BLIP_INFO_ID_COORD(int blip) { return Invoke<Vector3>(0xFA7C7F0AADF25D09, blip); }
inline BOOL DOES_BLIP_HAVE_GPS_ROUTE(int blip) { return Invoke<BOOL>(0xDD2238F57B977751, blip); }
inline void SET_WAYPOINT_OFF() { Invoke(0xA7E4E2D361C2627F); }
inline void SET_NEW_WAYPOINT(float x, float y) { Invoke(0xFE43368D2AA4F2FC, x, y); }
// type: GTA's GPS slot, 0 the waypoint's route, 1 a blip's (SET_BLIP_ROUTE), 2 the multi-point route
inline BOOL GET_POS_ALONG_GPS_TYPE_ROUTE(Vector3 *result, BOOL p1, float dist, int type) { return Invoke<BOOL>(0xF3162836C28F9DA5, result, p1, dist, type); }
// blips: sprite 8 is the waypoint's; REMOVE_BLIP zeroes the handle
inline int ADD_BLIP_FOR_COORD(float x, float y, float z) { return Invoke<int>(0x5A039BB0BCA604B6, x, y, z); }
inline BOOL DOES_BLIP_EXIST(int blip) { return Invoke<BOOL>(0xA6DB27D19ECBB7DA, blip); }
inline void REMOVE_BLIP(int *blip) { Invoke(0x86A652570E5F25DD, blip); }
inline void SET_BLIP_SPRITE(int blip, int sprite) { Invoke(0xDF735600A4696DAF, blip, sprite); }
inline void SET_BLIP_COLOUR(int blip, int colour) { Invoke(0x03D7FB09E75D6B7E, blip, colour); }
// a script's own line on the minimap and map, straight between its points
inline void CLEAR_GPS_CUSTOM_ROUTE() { Invoke(0xE6DE0561D9232A64); }
inline void START_GPS_CUSTOM_ROUTE(int hudColour, BOOL displayOnFoot, BOOL followPlayer) { Invoke(0xDB34E8D56FC13B08, hudColour, displayOnFoot, followPlayer); }
inline void ADD_POINT_TO_GPS_CUSTOM_ROUTE(float x, float y, float z) { Invoke(0x311438A071DD9B1A, x, y, z); }
inline void SET_GPS_CUSTOM_ROUTE_RENDER(BOOL on, int radarThickness, int mapThickness) { Invoke(0x900086F371220B6F, on, radarThickness, mapThickness); }
// a movie the game has loaded already ("minimap") gives a handle to that same movie
inline int REQUEST_SCALEFORM_MOVIE(const char *name) { return Invoke<int>(0x11FE353CF9733E6F, name); }
inline BOOL HAS_SCALEFORM_MOVIE_LOADED(int movie) { return Invoke<BOOL>(0x85F01B8D5B90570E, movie); }
inline BOOL BEGIN_SCALEFORM_MOVIE_METHOD(int movie, const char *method) { return Invoke<BOOL>(0xF6E48914C7A8694E, movie, method); }
inline void END_SCALEFORM_MOVIE_METHOD() { Invoke(0xC6796A8FFA375E53); }
// the big map (the minimap enlarged, as the game's own key shows it); switching it lays the minimap out afresh
inline void SET_BIGMAP_ACTIVE(BOOL toggleBigMap, BOOL showFullMap) { Invoke(0x231C8F89D0539D8F, toggleBigMap, showFullMap); }
// GTA's own GPS directions from the player to a point: direction (3 left, 4 right, 5 straight, 6/7 sharp left/right; 1
// still working it out) and the distance to the next junction in decimetres, written to 8-byte slots
inline int GENERATE_DIRECTIONS_TO_COORD(float x, float y, float z, BOOL p3, uint64_t *direction, uint64_t *p5, uint64_t *dist) {
  return Invoke<int>(0xF90125F1F79ECDF8, x, y, z, p3, direction, p5, dist);
}

// camera and HUD
inline Cam CREATE_CAM(const char *name, BOOL p1) { return Invoke<Cam>(0xC3981DCE61D9E13F, name, p1); }
inline void DESTROY_CAM(Cam c, BOOL p1) { Invoke(0x865908C81A2C22E9, c, p1); }
inline BOOL DOES_CAM_EXIST(Cam c) { return Invoke<BOOL>(0xA7A932170592B50E, c); }
inline void SET_CAM_ACTIVE(Cam c, BOOL a) { Invoke(0x026FB97D0A425F84, c, a); }
inline void SET_CAM_FOV(Cam c, float fov) { Invoke(0xB13C14F66A00D047, c, fov); }
inline void SET_CAM_NEAR_CLIP(Cam c, float d) { Invoke(0xC7848EFCCC545182, c, d); }
inline void SET_CAM_DOF_STRENGTH(Cam c, float strength) { Invoke(0x5EE29B4D7D5DF897, c, strength); }
inline void SET_CAM_MOTION_BLUR_STRENGTH(Cam c, float strength) { Invoke(0x6F0F77FBA9A8F2E6, c, strength); }
inline void SET_CAM_USE_SHALLOW_DOF_MODE(Cam c, BOOL on) { Invoke(0x16A96863A17552BB, c, on); }
inline void OVERRIDE_LODSCALE_THIS_FRAME(float scale) { Invoke(0xA76359FC80B2438E, scale); }
inline void SET_RANDOM_TRAINS(BOOL on) { Invoke(0x80D9F74197EA47D9, on); }
inline void DELETE_ALL_TRAINS() { Invoke(0x736A718577F39C7D); }
inline BOOL GET_WATER_HEIGHT_NO_WAVES(float x, float y, float z, float *h) { return Invoke<BOOL>(0x8EE6B53CE13A9794, x, y, z, h); }
inline BOOL GET_WATER_HEIGHT(float x, float y, float z, float *h) { return Invoke<BOOL>(0xF6829842C06AE524, x, y, z, h); }
inline BOOL TEST_PROBE_AGAINST_WATER(float x1, float y1, float z1, float x2, float y2, float z2, Vector3 *result) {
  return Invoke<BOOL>(0xFFA5D878809819DB, x1, y1, z1, x2, y2, z2, result);
}
// 0 no water, 1 water (height set; the segment probe sets the point where it meets the water), 2 blocked
inline int TEST_PROBE_AGAINST_ALL_WATER(float x1, float y1, float z1, float x2, float y2, float z2, int flags, Vector3 *p) {
  return Invoke<int>(0x8974647ED222EA5F, x1, y1, z1, x2, y2, z2, flags, p);
}
inline int TEST_VERTICAL_PROBE_AGAINST_ALL_WATER(float x, float y, float z, int flags, float *h) { return Invoke<int>(0x2B3451FA1E3142E2, x, y, z, flags, h); }
// the water override: 0 the game's waves, 1 fully the override's values
inline void WATER_OVERRIDE_SET_STRENGTH(float s) { Invoke(0xC54A08C85AE4D410, s); }
inline void WATER_OVERRIDE_SET_SHOREWAVEAMPLITUDE(float v) { Invoke(0xB8F87EAD7533B176, v); }
inline void WATER_OVERRIDE_SET_SHOREWAVEMINAMPLITUDE(float v) { Invoke(0xC3EAD29AB273ECE8, v); }
inline void WATER_OVERRIDE_SET_SHOREWAVEMAXAMPLITUDE(float v) { Invoke(0xA7A1127490312C36, v); }
inline void WATER_OVERRIDE_SET_OCEANNOISEMINAMPLITUDE(float v) { Invoke(0x31727907B2C43C55, v); }
inline void WATER_OVERRIDE_SET_OCEANWAVEAMPLITUDE(float v) { Invoke(0x405591EC8FD9096D, v); }
inline void WATER_OVERRIDE_SET_OCEANWAVEMINAMPLITUDE(float v) { Invoke(0xF751B16FB32ABC1D, v); }
inline void WATER_OVERRIDE_SET_OCEANWAVEMAXAMPLITUDE(float v) { Invoke(0xB3E6360DDE733E82, v); }
inline void WATER_OVERRIDE_SET_RIPPLEBUMPINESS(float v) { Invoke(0x7C9C0B1EEB1F9072, v); }
inline void WATER_OVERRIDE_SET_RIPPLEMINBUMPINESS(float v) { Invoke(0x6216B116083A7CB4, v); }
inline void WATER_OVERRIDE_SET_RIPPLEMAXBUMPINESS(float v) { Invoke(0x9F5E6BB6B34540DA, v); }
inline void WATER_OVERRIDE_SET_RIPPLEDISTURB(float v) { Invoke(0xB9854DFDE0D833D6, v); }
inline void SET_DEEP_OCEAN_SCALER(float v) { Invoke(0xB96B00E976BE977F, v); }
inline void RESET_DEEP_OCEAN_SCALER() { Invoke(0x5E5E99285AE812DB); }
inline void SET_WIND_SPEED(float v) { Invoke(0xEE09ECEDBABE47FC, v); }  // negative: the game's wind again
inline void HARD_ATTACH_CAM_TO_ENTITY(Cam c, Entity e, float xr, float yr, float zr, float x, float y, float z, BOOL relative) {
  Invoke(0x202A5ED9CE01D6E7, c, e, xr, yr, zr, x, y, z, relative);
}
inline void SET_CAM_COORD(Cam c, float x, float y, float z) { Invoke(0x4D41783FB745E42E, c, x, y, z); }
inline void SET_CAM_ROT(Cam c, float x, float y, float z, int order) { Invoke(0x85973643155D0B07, c, x, y, z, order); }
inline Vector3 GET_FINAL_RENDERED_CAM_COORD() { return Invoke<Vector3>(0xA200EB1EE790F448); }
// the game's view in cars: 0-2 third person near to far, 4 first person
inline void SET_FOLLOW_VEHICLE_CAM_VIEW_MODE(int mode) { Invoke(0xAC253D7842768F48, mode); }
inline int GET_FOLLOW_VEHICLE_CAM_VIEW_MODE() { return Invoke<int>(0xA4FF579AC0E3AAAE); }
inline BOOL IS_CINEMATIC_FIRST_PERSON_VEHICLE_INTERIOR_CAM_RENDERING() { return Invoke<BOOL>(0x4F32C0D5A90A9B40); }
inline void HIDE_HUD_AND_RADAR_THIS_FRAME() { Invoke(0x719FF505F097FD20); }
inline void SET_FOCUS_POS_AND_VEL(float x, float y, float z, float vx, float vy, float vz) { Invoke(0xBB7454BAFF08FE25, x, y, z, vx, vy, vz); }
inline void CLEAR_FOCUS() { Invoke(0x31B73D1EA9F01DA2); }
inline void RENDER_SCRIPT_CAMS(BOOL render, BOOL ease, int easeTime, BOOL p3, BOOL p4, int p5) { Invoke(0x07E5B515DB0636FC, render, ease, easeTime, p3, p4, p5); }
inline void FREEZE_MICROPHONE() { Invoke(0xD57AAAE0E2214D11); }
inline BOOL IS_RADAR_HIDDEN() { return Invoke<BOOL>(0x157F93B036700462); }
// script draw positions anchored to a side of the safe zone, as frontend.xml places the HUD: align 'L'/'R'/'C', 'T'/'B'/'C'
inline void SET_SCRIPT_GFX_ALIGN(int horizontal, int vertical) { Invoke(0xB8A850F20A067EB6, horizontal, vertical); }
inline void RESET_SCRIPT_GFX_ALIGN() { Invoke(0xE3A3DB414A373DAB); }
inline void GET_SCRIPT_GFX_ALIGN_POSITION(float x, float y, float *screenX, float *screenY) { Invoke(0x6DD8F5AA635EB4B2, x, y, screenX, screenY); }
inline void HIDE_HELP_TEXT_THIS_FRAME() { Invoke(0xD46923FC481CA285); }
inline void THEFEED_HIDE_THIS_FRAME() { Invoke(0x25F87B30C382FCA7); }
inline void CLEAR_PRINTS() { Invoke(0xCC33FA791322B9D9); }
// screen coordinates 0-1, the rectangle's center and size
inline void DRAW_RECT(float x, float y, float w, float h, int r, int g, int b, int a, BOOL p8) { Invoke(0x3A618A217E5154F0, x, y, w, h, r, g, b, a, p8); }
// in the world, for one frame: a depth-tested line, a one-sided triangle (seen from where its corners go counterclockwise)
inline void DRAW_LINE(float x1, float y1, float z1, float x2, float y2, float z2, int r, int g, int b, int a) {
  Invoke(0x6B7256074AE34680, x1, y1, z1, x2, y2, z2, r, g, b, a);
}
inline void DRAW_POLY(float x1, float y1, float z1, float x2, float y2, float z2, float x3, float y3, float z3, int r, int g, int b, int a) {
  Invoke(0xAC26716048436851, x1, y1, z1, x2, y2, z2, x3, y3, z3, r, g, b, a);
}
inline void DRAW_MARKER(int type, float x, float y, float z, float dirX, float dirY, float dirZ, float rotX, float rotY, float rotZ, float scaleX,
                        float scaleY, float scaleZ, int r, int g, int b, int a, BOOL bob, BOOL faceCamera, int rotOrder, BOOL rotate,
                        const char *dict, const char *name, BOOL invert) {
  Invoke(0x28477EC23D892089, type, x, y, z, dirX, dirY, dirZ, rotX, rotY, rotZ, scaleX, scaleY, scaleZ, r, g, b, a, bob, faceCamera, rotOrder,
         rotate, dict, name, invert);
}
inline void SET_TEXT_FONT(int font) { Invoke(0x66E0276CC5F6B9DA, font); }
inline void SET_TEXT_SCALE(float scale, float size) { Invoke(0x07C837F9A01C34C9, scale, size); }
inline void SET_TEXT_COLOUR(int r, int g, int b, int a) { Invoke(0xBE6B23FFA53FB442, r, g, b, a); }
inline void SET_TEXT_OUTLINE() { Invoke(0x2513DFB0FB8400FE); }
inline void SET_TEXT_JUSTIFICATION(int justify) { Invoke(0x4E096588B13FFECA, justify); }  // 0 centre, 1 left, 2 right
inline void SET_TEXT_WRAP(float start, float end) { Invoke(0x63145D9C883A1A70, start, end); }
inline void SET_DRAW_ORIGIN(float x, float y, float z, BOOL is2d) { Invoke(0xAA0008F3BBB8F416, x, y, z, is2d); }  // text after it is placed from this point on screen
inline void CLEAR_DRAW_ORIGIN() { Invoke(0xFF0B610F6BE0D7AF); }
inline void DISPLAY_ONSCREEN_KEYBOARD(int type, const char *title, const char *p2, const char *text, const char *c1, const char *c2, const char *c3, int maxLen) {
  Invoke(0x00DC833F2568DBF6, type, title, p2, text, c1, c2, c3, maxLen);
}
inline int UPDATE_ONSCREEN_KEYBOARD() { return Invoke<int>(0x0CF2B696BBF945AE); }  // 0 typing, 1 entered, 2 cancelled
inline const char *GET_ONSCREEN_KEYBOARD_RESULT() { return Invoke<const char *>(0x8362B09B91893647); }
inline void CANCEL_ONSCREEN_KEYBOARD() { Invoke(0x58A39BE597CE99CD); }
inline void BEGIN_TEXT_COMMAND_DISPLAY_TEXT(const char *fmt) { Invoke(0x25FBB336DF1804CB, fmt); }
inline void ADD_TEXT_COMPONENT_SUBSTRING_PLAYER_NAME(const char *s) { Invoke(0x6C188BE134E074AA, s); }
inline void END_TEXT_COMMAND_DISPLAY_TEXT(float x, float y, int p2) { Invoke(0xCD015E5BB0D96A57, x, y, p2); }

// controls
inline BOOL SET_CONTROL_VALUE_NEXT_FRAME(int control, int action, float v) { return Invoke<BOOL>(0xE8A25867FBA3B05E, control, action, v); }
inline void DISABLE_CONTROL_ACTION(int control, int action, BOOL related) { Invoke(0xFE99B66D079CF6BC, control, action, related); }
inline float GET_DISABLED_CONTROL_NORMAL(int control, int action) { return Invoke<float>(0x11E65974A982637C, control, action); }
inline float GET_CONTROL_NORMAL(int control, int action) { return Invoke<float>(0xEC3C9B8D5327B563, control, action); }
inline void DISABLE_ALL_CONTROL_ACTIONS(int control) { Invoke(0x5F4B6931816E599B, control); }
inline void ENABLE_CONTROL_ACTION(int control, int action, BOOL enable) { Invoke(0x351220255D64C155, control, action, enable); }
inline BOOL IS_DISABLED_CONTROL_JUST_PRESSED(int control, int action) { return Invoke<BOOL>(0x91AEF906BCA88877, control, action); }
inline BOOL IS_USING_KEYBOARD_AND_MOUSE(int control) { return Invoke<BOOL>(0xA571D46727E2B718, control); }

// free camera
inline Vector3 GET_GAMEPLAY_CAM_COORD() { return Invoke<Vector3>(0x14D6F5678D8F1B37); }
inline Vector3 GET_GAMEPLAY_CAM_ROT(int order) { return Invoke<Vector3>(0x837765A25378F0BB, order); }
inline BOOL IS_CAM_RENDERING(Cam c) { return Invoke<BOOL>(0x02EC0AF5C5A49B7A, c); }
inline void SET_PLAYER_INVINCIBLE(int player, BOOL on) { Invoke(0x239528EACDC3E7DE, player, on); }
inline void SET_EVERYONE_IGNORE_PLAYER(int player, BOOL on) { Invoke(0x8EEDA153AD141BA4, player, on); }
inline void SET_POLICE_IGNORE_PLAYER(int player, BOOL on) { Invoke(0x32C62AA929C2DA6A, player, on); }
inline BOOL HAS_COLLISION_LOADED_AROUND_ENTITY(Entity e) { return Invoke<BOOL>(0xE9676F61BC0B3321, e); }

enum Input {
  INPUT_LOOK_LR = 1,
  INPUT_LOOK_UD = 2,
  INPUT_PHONE = 27,
  INPUT_VEH_MOVE_LR = 59,
  INPUT_VEH_AIM = 68,
  INPUT_VEH_ATTACK = 69,
  INPUT_VEH_ACCELERATE = 71,
  INPUT_VEH_BRAKE = 72,
  INPUT_VEH_EXIT = 75,
  INPUT_VEH_HANDBRAKE = 76,
  INPUT_VEH_HORN = 86,
  INPUT_FRONTEND_PAUSE = 199,
  INPUT_FRONTEND_PAUSE_ALTERNATE = 200,
  INPUT_CURSOR_SCROLL_UP = 241,
  INPUT_CURSOR_SCROLL_DOWN = 242,
};

}  // namespace nat
