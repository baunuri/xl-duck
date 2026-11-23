# XL Duck playground

The trained xl_duck_md policies (walk, stand, velstand once it has checkpoints) in MuJoCo WASM in the browser,
phone first. Same loop as `train/src/xl_duck_md/play.py`: same compiled model (MJB from `robot.sim_spec`, visual
meshes split off), 61-D obs, RX-28 PD + DC-motor clip with the goal clamped to the joint range, 200 Hz physics,
50 Hz policy. `sim.js` is the loop (no DOM), `main.js` the page, `parity.mjs` the check against play.py.

UI: left stick vx (up) / turn (±0.4 m/s, ±1.0 rad/s), right stick head pitch / yaw (whole trained range, added
to the sliders), shove pad (velocity kick in the robot frame, strength slider), start pose + reset, policy menu
(auto = walk upright, stand once tilted > 45°, walk again < 18°), "head / body" panel: head pose sliders (all
policies) and body height / roll / pitch (only the stand-family and velstand policies learned it, while standing).
Keys: WS vx, QE turn, AD sideways (±0.3 m/s), IJKL head, arrows shove, Backspace reset. Gamepad: left stick vx /
turn, right stick head, d-pad shoves, B / Start reset.
`?policy=walk|stand|auto&start=back` preselect.
skate (once exported with `export_web --skate CKPT`): the skate model with the CAD sole / hubs / tires; W / S or
the stick = forward / backward (the policy's `vx` range), centre = stop, A / D = turn (`wz`, policies trained with
turning); no head / body commands.

```sh
cd web/playground && npm install                         # once: @mujoco/mujoco 3.16.0 (= the venv's mujoco), ort-web, three

# export / refresh with newer checkpoints (newest of each task by default)
cd train && .venv/bin/python -m xl_duck_md.export_web [--walk CKPT] [--stand CKPT] [--velstand CKPT] [--parity]

# parity with play.py (needs --parity above)
cd web/playground && node parity.mjs 8

# serve on the LAN (plain static server: single-threaded wasm, no COOP/COEP needed)
cd web/playground; setsid nohup python3 serve.py 8765 > server.log 2>&1 < /dev/null & echo $! > .server.pid
kill $(cat .server.pid)                                   # stop (from web/playground)
```

Open `http://<this machine's LAN IP>:8765/` (`hostname -I`). Re-exporting needs no server restart; reload the page (serve.py sends no-cache, so a reload gets the new files).
