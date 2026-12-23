# Simulation Videos

- Record experiment videos from the live Isaac Sim scene camera while PhysX runs, including the initial state and the terminal state. Use `quality_reports/26-12-10-net_suspended_ball_generalization/video/` as the reference for camera framing, resolution, playback speed, and event overlays.
- Save the matching scenario, physics step, policy or controller, and terminal outcome with each recording. A rerun that changes the outcome must be labeled with the outcome it actually recorded.
- Keep trajectory files and plots as diagnostic data. Do not export animations drawn from them or use reconstructed scenes as simulation video deliverables.
- For archived Crazyflie cases use `bash scripts/record_crazyflie_isaac.sh RUN_DIRECTORY SLOT OUTPUT.mp4`.
