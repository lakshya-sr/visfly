# Rascal 110 JSBSim assets

These files are the FlightGear Rascal 110 dynamics model as adapted for ArduPilot SITL. They come from `Tools/autotest/aircraft/Rascal/` in [ArduPilot revision d9c5097](https://github.com/ArduPilot/ardupilot/tree/d9c5097c3d8333435712ffed86bca8ce00c4bb46/Tools/autotest/aircraft/Rascal). The aircraft contributors are credited in [the upstream FlightGear configuration](https://github.com/ArduPilot/ardupilot/blob/d9c5097c3d8333435712ffed86bca8ce00c4bb46/Tools/autotest/aircraft/Rascal/Rascal110-JSBSim-set.xml). The [upstream license](COPYING.txt) is included.

Visfly removes the top-level TCP input from `Rascal.xml` because it drives JSBSim through its Python API. The aerodynamics, mass, electric propulsion, and propeller data are the upstream definitions. Engine files live under `engine/` so JSBSim can resolve them without a FlightGear installation.
