# HR DeepSec demo

This example uses a shared LangChain agent and an OCI Generative AI chat model to query synthetic HR data through an Oracle Database pool configured for DeepSec. Each agent invocation runs inside the corresponding user's security context. The database policy determines which rows the tool returns; the model receives those rows.

Use Node.js 24, a DeepSec-enabled node-oracledb build and matching typings, and a database configured with the required policies, role mappings, and EUSC support. Use synthetic HR data and an approved model endpoint.

Configure `.envcloud` with:

- `OCI_CONFIG_FILEPATH`, `OCI_CONFIG_PROFILE`, `OCI_REGION`, `OCI_ENDPOINT`, `OCI_COMPARTMENT_ID`, and `OCI_MODEL_ID` for OCI Generative AI.
- `NODE_ORACLEDB_USER`, `NODE_ORACLEDB_PASSWORD`, `NODE_ORACLEDB_CONNECTIONSTRING`, `NODE_ORACLEDB_WALLET_LOCATION`, and `NODE_ORACLEDB_WALLET_PASSWORD` for the database.
- `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_AUTHORITY`, and `AZURE_DB_SCOPE` for Azure OBO.
- `MANAGER_TOKEN` and `EMPLOYEE_TOKEN` for the two end users.

Run the agent with:

```sh
NODE_PATH=$(npm root -g) npx tsx --env-file=.envcloud ./agent.ts
```

The OCI request uses the installed Undici transport to address a fetch compatibility issue observed in this environment. The transport override and one-attempt OCI retry configuration are specific to this example's environment.

The agent's response illustrates the policy; it does not independently verify it. For regression testing, inspect the actual tool results and verify the database policy for each user. The optional `standalone-package.ts` requires a compatible `@oracle/langchain-oracledb` build.

For the synthetic sample data shown in the blog, run the concurrent authorization check with:

```sh
NODE_PATH=$(npm root -g) npx tsx --env-file=.envcloud ./deepsec-concurrency.ts
```

It checks the expected salary values with pool sizes of one and four. Update its assertions if the sample data or policies differ.
