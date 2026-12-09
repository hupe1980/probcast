# Security policy

wattcast will read forecasts and observations from files and other parties. On any input, each of these
is a bug; please report it privately:

- a panic, a hang, or unbounded memory;
- a score that differs from its documented definition for any input, including empty or non-finite values;
- a forecast accepted whose quantiles are not ordered, without an error.

## Reporting

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/hupe1980/wattcast/security/advisories/new)
rather than a public issue.

## Supported versions

Until 1.0, only the latest release receives fixes.
