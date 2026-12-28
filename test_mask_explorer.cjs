// Offline checks of the actual inline script with simulated canvas and PNG decoding.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const test = require('node:test');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, 'mask_explorer.html'), 'utf8')
  .split('<script>')[1].split('</script>')[0];

function harness() {
  const nodes = {};
  function element() {
    return {
      style: {}, setAttribute() {}, replaceChildren() {},
      insertRow: () => ({insertCell: () => ({})}),
      getContext: () => ({
        createImageData: (w,h) => ({data:new Uint8ClampedArray(w*h*4)}),
        putImageData() {}, drawImage(img) { this.image = img; },
        getImageData() { return {data:this.image.rgba}; }
      })
    };
  }
  const sandbox = vm.createContext({
    document: {
      getElementById: id => nodes[id] ??= element(),
      createElement: element, querySelectorAll: () => []
    },
    DOMException, createImageBitmap: async file => file
  });
  vm.runInContext(source, sandbox);
  return {nodes, load:sandbox.load, reset:sandbox.example};
}

function png(values) {
  const header = Buffer.alloc(24);
  header.writeUInt32BE(0x89504e47);
  header.writeUInt32BE(0x0d0a1a0a,4);
  header.writeUInt32BE(values.length,16);
  header.writeUInt32BE(1,20);
  return {
    width: values.length, height:1, close() {},
    slice: () => ({arrayBuffer: async () => header.buffer}),
    rgba: values.flatMap(v => v===null ? [255,255,255,0] : [v,v,v,255])
  };
}

test('triple overlap contributes only one shared pixel', async () => {
  const {nodes,load} = harness();
  await load([png([255,255,0,0]),png([0,255,255,0]),png([0,255,0,0])]);
  assert.equal(nodes.pixels.textContent,'3');
  assert.equal(nodes.shared.textContent,'1');
  assert.equal(nodes.coverage.textContent,'75.00%');
  assert.equal(nodes.count.textContent,3);
});

test('empty, transparent and boundary values', async () => {
  const {nodes,load} = harness();
  await load([png([0,null,127,128]),png([0,0,0,0])]);
  assert.equal(nodes.count.textContent,1);
  assert.equal(nodes.coverage.textContent,'25.00%');
});

test('invalid dimensions retain previous data and source label', async () => {
  const {nodes,load} = harness();
  await load([png([255,0]),png([0])]);
  assert.match(nodes.status.textContent,/identical dimensions/);
  assert.match(nodes.source.textContent,/Synthetic/);
  assert.equal(nodes.count.textContent,4);
});

test('reset cancels a pending selection', async () => {
  const {nodes,load,reset} = harness();
  const pending=load([png([255])]);
  reset();
  await pending;
  assert.match(nodes.source.textContent,/Synthetic/);
});

test('malformed image header produces an actionable error', async () => {
  const {nodes,load} = harness();
  await load([new Blob(['bad'])]);
  assert.match(nodes.status.textContent,/valid PNG/);
});
