### Fixed

- The frontend decided it was running in production with
  `window.location.hostname === 'oelala.xyz'`, so a visit to `www.oelala.xyz` — or any other
  hostname on the zone — fell through to the localhost branches and every API call went to
  `http://localhost:7998`. The check now matches the zone, and a lookalike domain such as
  `oelala.xyz.example.com` still resolves to the local configuration.
