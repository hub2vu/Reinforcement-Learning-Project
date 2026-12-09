// Scratch: can the newest tldraw schema migrate and validate structure_now.tldr?
const fs = require('fs');
const { createTLSchema } = require('@tldraw/tlschema');
const file = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const schema = createTLSchema();
const store = Object.fromEntries(file.records.map((r) => [r.id, r]));
const result = schema.migrateStoreSnapshot({ store, schema: file.schema });
const version = JSON.parse(fs.readFileSync(__dirname + '/node_modules/@tldraw/tlschema/package.json', 'utf8')).version;
console.log('tlschema', version, 'migration:', result.type, result.reason || '');
if (result.type === 'success') {
  let n = 0;
  for (const r of Object.values(result.value)) { schema.types[r.typeName].validate(r); n++; }
  const sample = Object.values(result.value).find((r) => r.type === 'geo');
  console.log('validated', n, 'records; geo props keys:', Object.keys(sample.props).join(','));
}
