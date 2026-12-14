### Fixed

- **Thirteen high-severity dependency advisories in the frontend.** `npm audit fix` resolved every one
  within the ranges the tree already allowed, with no major bumps: brace-expansion 5.1.4, browserslist
  4.29.6, ws 8.23.2, nanoid 3.3.20, postcss 8.5.35, source-map-js 1.3.0, vite 7.3.8, zod 4.6.7,
  cross-spawn 7.1.2, glob 13.0.7, minimatch 10.2.6 and @babel/core 7.29.19. `npm audit` went from
  thirteen findings (8 high, 1 critical) to five moderate ones that need major bumps inside the Sentry
  plugin chain and `glob`.
