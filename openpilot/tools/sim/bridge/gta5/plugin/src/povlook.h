// Wider look-around for the game's own first-person camera in cars. Its limits are camera metadata the game loads from
// cameras.ymt (camCinematicMountedCameraMetadata), with no native to change them, so they are found in the game's heap
// and edited in place; off, the game's own values are put back.
#pragma once
#include <functional>
#include <string>

namespace povlook {

// call each tick: the first call starts the search on a thread of its own; once it has found the cameras, their limits
// are widened while `wide`, else the game's own
void Step(bool wide, std::function<void(const std::string &)> log);
// as JSON: what was found and whether the limits are widened
std::string State();
// logs each running first-person camera's state (its limit blends and copies), on a thread of its own
void ProbeCameras(std::function<void(const std::string &)> log);
// puts the game's own limits back and stops the search, before this module unloads
void Shutdown();

}  // namespace povlook
