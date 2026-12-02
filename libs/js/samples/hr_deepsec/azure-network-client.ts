import type { INetworkModule, NetworkRequestOptions, NetworkResponse } from '@azure/msal-node';
import { EnvHttpProxyAgent, fetch } from 'undici';

// Reuse one dispatcher for Azure requests, honoring HTTP(S)_PROXY and NO_PROXY.
const hasProxy = Boolean(process.env.HTTPS_PROXY || process.env.https_proxy ||
  process.env.HTTP_PROXY || process.env.http_proxy);
const dispatcher = hasProxy ? new EnvHttpProxyAgent() : undefined;

async function request<T>(method: 'GET' | 'POST', url: string,
  options: NetworkRequestOptions = {}, timeout = 30000): Promise<NetworkResponse<T>> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(url, {
      method, headers: options.headers, body: options.body,
      signal: controller.signal, dispatcher,
    });
    const text = await response.text();
    let body: T;
    try {
      body = (text ? JSON.parse(text) : {}) as T;
    } catch {
      throw new Error(`Invalid JSON response from Azure: HTTP ${response.status}`);
    }
    return { status: response.status, headers: Object.fromEntries(response.headers.entries()), body };
  } finally {
    clearTimeout(timer);
  }
}

export const azureNetworkClient: INetworkModule | undefined = dispatcher ? {
  sendGetRequestAsync: (url, options, timeout) => request('GET', url, options, timeout),
  sendPostRequestAsync: (url, options) => request('POST', url, options),
} : undefined;

export async function closeNetworkClient(): Promise<void> {
  await dispatcher?.close();
}
