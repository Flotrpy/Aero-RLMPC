# Security policy

## Scope

Aero-RLMPC is an educational, non-operational simulation study. It uses normalized toy physics and a synthetic atmosphere. It is not flight-control guidance, is not validated against any real vehicle, and must not be used to control, design or certify any real system. Issues about physical or operational safety of a real vehicle are out of scope because the software makes no such claim.

In scope are weaknesses in the code and tooling of this repository, for example:

- unsafe handling of untrusted input in the command-line scripts, configuration loaders or result readers (path handling, deserialization, injection into generated reports);
- vulnerable pinned or ranged dependencies listed in `pyproject.toml`, `requirements.txt` or `requirements-dev.txt`;
- problems in the GitHub Actions workflow, such as excessive token permissions.

The project reads only local files, makes no network requests when it runs, and handles no credentials. Dependency installation and the CPU PyTorch wheel index are the only network use, and they happen in the setup steps.

## Supported versions

There is no tagged release yet. Security fixes are made on the `main` branch.

## Reporting a vulnerability

Please do not open a public issue with exploit details.

1. Use GitHub private vulnerability reporting for the repository (Security tab, "Report a vulnerability") if it is available.
2. Otherwise open a public issue that says only that you have a security report and asks for a private way to send it. Do not include the details in that issue.

Please include the affected file or command, the version or commit, and steps to reproduce. The project has a single maintainer, so replies are best effort and there is no fixed response time.
