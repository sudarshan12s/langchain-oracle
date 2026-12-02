// Integration check for the synthetic HR data and policies used in the blog.
import assert from 'node:assert/strict';
import { createPool, env, queryEmployees, withUser } from './database.js';
import { closeNetworkClient } from './azure-network-client.js';

try {
  for (const poolMax of [1, 4]) {
    const pool = await createPool(poolMax);
    try {
      const [manager, employee] = await Promise.all([
        withUser(env('MANAGER_TOKEN'), () => queryEmployees(pool)),
        withUser(env('EMPLOYEE_TOKEN'), () => queryEmployees(pool)),
      ]);
      const salaries = (rows: Record<string, unknown>[]) =>
        rows.map(row => Number(row.SALARY)).sort((a, b) => a - b);
      assert.deepEqual(salaries(manager), [116000, 118000, 125000, 175000]);
      assert.equal(employee.length, 1);
      assert.equal(Number(employee[0].EMPLOYEE_ID), 103);
      assert.equal(Number(employee[0].SALARY), 116000);
      console.log(`DeepSec concurrent check passed (poolMax=${poolMax})`);
    } finally {
      await pool.close(10);
    }
  }
} finally {
  await closeNetworkClient();
}
