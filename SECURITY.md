# Security

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private
vulnerability reporting instead: on the repository page, open the **Security**
tab and choose **Report a vulnerability**. Include what you found, how to
reproduce it and what an attacker could gain.

## Rules this repository follows

**No secrets and no connection details in the repository.** Neither the code
nor the settings file contains endpoints, account names or credentials, and the
settings file has no place for them: it holds run parameters only.
`configs/settings.yaml`, checkpoints and run outputs are git-ignored.

**Connectors stay outside.** If your project adds a connector to a real system,
keep its connection details out of version control and out of logs, exceptions
and result records.

**No data and no trained models.** The repository ships a random data
generator and a placeholder model. Do not add recorded data, trained weights,
or names that identify a real system, customer or deployment.

**Weights are loaded as data.** Checkpoints are loaded with
`weights_only=True`. Only load checkpoints from storage you control.

## If a secret is committed

1. Revoke or rotate it first. Removing the commit does not make a leaked
   secret safe again.
2. Then remove it from the history and force-push, and tell the maintainers.
