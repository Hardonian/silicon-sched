# systemd user units

Optional user-level unit for running the read-only loopback API at login.
Nothing is installed by `silicon-sched` itself; copy the unit and opt in.

```bash
mkdir -p ~/.config/systemd/user
cp contrib/systemd/silicon-sched-serve.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now silicon-sched-serve.service
systemctl --user status silicon-sched-serve.service
curl -s http://127.0.0.1:11490/healthz
curl -s http://127.0.0.1:11490/metrics | head
```

Notes:

- The unit runs `silicon-sched` from `PATH` via `/usr/bin/env`; install the
  package in a user-visible environment (`uv tool install silicon-sched` or
  `pip install --user`) before enabling it.
- `ProtectSystem=strict` leaves the state dir readable; the API is read-only
  and does not need write access to leases. To pin a policy or topology, add
  `--policy /path/to/policy.toml` / `--topology /path/to/topology.json` to
  `ExecStart` and adjust filesystem access accordingly.
- The API binds `127.0.0.1:11490` only. For a non-loopback bind you must pass
  `--allow-non-loopback` explicitly and understand the exposure.
- Optional metrics scrape: point Prometheus at
  `http://127.0.0.1:11490/metrics` or run
  `silicon-sched export-metrics --endpoint http://127.0.0.1:4318/v1/metrics`
  from a timer of your own.
- Remove with `systemctl --user disable --now silicon-sched-serve.service` and
  delete `~/.config/systemd/user/silicon-sched-serve.service`.
