import oracledb from 'oracledb';
import 'oracledb/plugins/token/endUserSecurityProvider';
import { Document } from '@langchain/core/documents';
import { azureNetworkClient } from './azure-network-client.js';
export const DEMO_QUERY = `SELECT *
FROM hr.employees
ORDER BY employee_id
FETCH FIRST 100 ROWS ONLY`;

export function env(name: string): string {
  const value = process.env[name];
  if (!value?.trim()) throw new Error(`Missing ${name}`);
  return value;
}

export const securityContextProvider =
  oracledb.getSecurityContextProvider();

export function createPool(poolMax = 4) {
  return oracledb.createPool({
    user: env('NODE_ORACLEDB_USER'),
    password: env('NODE_ORACLEDB_PASSWORD'),
    connectString: env('NODE_ORACLEDB_CONNECTIONSTRING'),
    poolMin: 0, poolMax, poolIncrement: 1,
    walletLocation:  env('NODE_ORACLEDB_WALLET_LOCATION'),
    walletPassword: env('NODE_ORACLEDB_WALLET_PASSWORD'),
    endUserSecParams: {
      spiType: 'azure',
      authFlow: 'onBehalfOf',
      clientId: env('AZURE_CLIENT_ID'),
      clientSecret: env('AZURE_CLIENT_SECRET'),
      authority: env('AZURE_AUTHORITY'),
      scopes: env('AZURE_DB_SCOPE'),
      proxy: azureNetworkClient,
      contextResolution: 'connection',
    },
  });
}

export function withUser<T>(token: string, fn: () => Promise<T>) {
  if (!token?.trim()) throw new Error('User token required');
  return securityContextProvider.runWithContext(
    { endUserToken: token }, fn);
}

export async function queryEmployees(pool: oracledb.Pool) {
  const token = securityContextProvider.getCurrentContext()?.endUserToken;
  if (typeof token !== 'string' || !token.trim()) {
    throw new Error('DeepSec context required');
  }
  const conn = await pool.getConnection();
  try {
    const result = await conn.execute<Record<string, unknown>>(
      DEMO_QUERY, [], { outFormat: oracledb.OUT_FORMAT_OBJECT });
    return result.rows ?? [];
  } finally {
    await conn.close();
  }
}

export async function loadEmployees(pool: oracledb.Pool) {
  const rows = await queryEmployees(pool);
  return rows.map(row => new Document({
    pageContent: JSON.stringify(row),
    metadata: { source: 'HR.EMPLOYEES' },
  }));
}
