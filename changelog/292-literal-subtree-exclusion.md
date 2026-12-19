### Fixed

- **The subtree exclusion pathspec is literal.** A checkout whose directory name contains glob
  characters — an audited tree named `old[1]` inside a surviving repository — made
  `:(exclude)old[1]` match a sibling `old1` instead of itself, so a reference in that sibling was
  omitted from both inventories and `git grep` and the CLI could exit 0. The pathspec is now
  `:(exclude,literal)`; regression with the sibling `old[1]` tree and `old1` file.
