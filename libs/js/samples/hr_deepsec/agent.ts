import { createAgent, tool } from 'langchain';
import { OciGenAiGenericChat } from '@oracle/langchain-oci';
import {
  ConfigFileAuthenticationDetailsProvider,
  MaxAttemptsTerminationStrategy,
} from 'oci-common';
import { GenerativeAiInferenceClient } from 'oci-generativeaiinference';
import { fetch as undiciFetch } from 'undici';

import { z } from 'zod';
import { createPool, env, withUser, queryEmployees } from './database.js';
import { closeNetworkClient } from './azure-network-client.js';

function getOciEndpoint(): string {
  const configuredEndpoint = env('OCI_ENDPOINT');
  const endpoint = new URL(
    configuredEndpoint.includes('://')
      ? configuredEndpoint
      : `https://${configuredEndpoint}`,
  );
  if (endpoint.protocol !== 'https:' || endpoint.username || endpoint.password ||
      endpoint.pathname !== '/' || endpoint.search || endpoint.hash) {
    throw new Error('OCI_ENDPOINT must be a valid HTTPS origin');
  }
  return endpoint.origin;
}

// This environment needs the installed Undici transport for OCI requests.
const originalFetch = globalThis.fetch;
const ociEndpointHost = new URL(getOciEndpoint()).hostname;
globalThis.fetch = async (input, init) => {
  const requestUrl = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
  if (new URL(requestUrl).hostname === ociEndpointHost) {
    return await undiciFetch(input as any, init as any) as unknown as Response;
  }
  return await originalFetch.call(globalThis, input, init);
};

function getOciClient(): GenerativeAiInferenceClient {
  const client = new GenerativeAiInferenceClient(
    {
      authenticationDetailsProvider: new ConfigFileAuthenticationDetailsProvider(
        env('OCI_CONFIG_FILEPATH'),
        env('OCI_CONFIG_PROFILE'),
      ),
    },
    {
      retryConfiguration: {
        terminationStrategy: new MaxAttemptsTerminationStrategy(1),
      },
    },
  );
  client.regionId = env('OCI_REGION');
  client.endpoint = getOciEndpoint();

  return client;
}

try {
  const ociClient = getOciClient();
  try {
    const model = new OciGenAiGenericChat({
      client: ociClient,
      compartmentId: env('OCI_COMPARTMENT_ID'),
      onDemandModelId: env('OCI_MODEL_ID'),
    });
    const pool = await createPool();
    try {
      const readEmployees = tool(async () => {
        return JSON.stringify(await queryEmployees(pool));
      }, {
        name: 'read_employees',
        description: 'Read employee rows authorized by Oracle Database.',
        schema: z.object({}),
      });
      const agent = createAgent({
        model,
        tools: [readEmployees],
        systemPrompt: 'Use read_employees for salary questions. ' +
          'Report only returned values. Never infer hidden salaries.',
      });
      for (const name of ['MANAGER', 'EMPLOYEE']) {
        const result = await withUser(env(`${name}_TOKEN`), () =>
          agent.invoke({ messages: [{ role: 'user',
            content: 'Which employee salaries can I see?' }] }));
        console.log(name, result.messages.at(-1)?.content);
      }
    } finally {
      await pool.close(10);
    }
  } finally {
    ociClient.close();
  }
} finally {
  try {
    await closeNetworkClient();
  } finally {
    globalThis.fetch = originalFetch;
  }
}
