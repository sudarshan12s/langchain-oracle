import { closeNetworkClient } from './azure-network-client.js';
import { createPool, env, withUser, loadEmployees } from './database.js';
import { BaseDocumentLoader } from '@langchain/core/document_loaders/base';
import type { Pool } from 'oracledb';

// Custom loader for the exact SQL query; no vector table required.
class EmployeeLoader extends BaseDocumentLoader {
  constructor(private readonly pool: Pool) { super(); }
  async load() { return loadEmployees(this.pool); }
}

try {
  const pool = await createPool();
  try {
    const loader = new EmployeeLoader(pool);
    for (const name of ['MANAGER', 'EMPLOYEE']) {
      const docs = await withUser(env(`${name}_TOKEN`), () => loader.load());
      console.log(name, docs.map(d => JSON.parse(d.pageContent)));
    }
  } finally {
    await pool.close(10);
  }

} finally {
  await closeNetworkClient();
}
