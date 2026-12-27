### Fixed
- Legacy-reference audit 1.0.2 includes runtime system-unit overrides in its default scan and inspects linked drop-in/dependency directories themselves before following their contents, including dangling links.
- Strengthen relative-root symlink regression coverage through the unit scanner and verify repository findings retain actual matching content and line numbers.
