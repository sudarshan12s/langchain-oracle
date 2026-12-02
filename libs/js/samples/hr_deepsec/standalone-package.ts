import { closeNetworkClient } from './azure-network-client.js';
// Requires a package build exporting OracleQueryResultLoader.
// Verify the constructor options against that build before use.
import { OracleQueryResultLoader } from '@oracle/langchain-oracledb';
import { createPool, env, withUser, DEMO_QUERY } from './database.js';

try {
  const pool = await createPool();
  try {
    for (const name of ['MANAGER', 'EMPLOYEE']) {
      const docs = await withUser(env(`${name}_TOKEN`), async () => {
        const conn = await pool.getConnection();
        try {
          // Illustrative constructor pending confirmation in the target build.
          const loader = new OracleQueryResultLoader(conn, { query: DEMO_QUERY });
          return await loader.load();
        } finally { await conn.close(); }
      });
      console.log(name, docs.map(d => d.pageContent));
    }
  } finally { await pool.close(10); }

} finally {
  await closeNetworkClient();
}
