// Browser regression. node --test cannot run it: see "Check" in web/README.md.
async page => {
  await page.reload();
  await page.evaluate(() => {
    const Native = window.AudioContext;
    const synth = new Native();
    window.probe = { synth, requests: [], tracks: [], contexts: [] };
    window.AudioContext = class extends Native {
      constructor(...args) { super(...args); probe.contexts.push(this); }
    };
    navigator.mediaDevices.getUserMedia = async () => {
      await new Promise(resolve => probe.requests.push(resolve));
      await synth.resume();
      const dest = synth.createMediaStreamDestination();
      probe.tracks.push(...dest.stream.getTracks());
      return dest.stream;
    };
  });
  const record = page.locator('#record');
  const file = page.locator('#file');
  await record.click({timeout: 10000});
  const locked = await file.isDisabled() && await record.isDisabled();
  await page.evaluate(() => {
    document.querySelector('#record').dispatchEvent(new Event('click'));
    const file = document.querySelector('#file');
    const dt = new DataTransfer();
    dt.items.add(new File(['broken'], 'broken.wav'));
    file.files = dt.files;
    file.dispatchEvent(new Event('change'));
  });
  const exclusive = await page.evaluate(() => probe.requests.length === 1 && !probe.contexts.length);
  if (!locked || !exclusive) throw Error('concurrent input during permission request');
  await page.evaluate(() => probe.requests[0]());
  await page.waitForFunction(() => document.querySelector('#record').textContent === 'Stop', null, {timeout:5000});
  await record.click();
  await page.waitForFunction(() => !document.querySelector('#file').disabled, null, {timeout:5000});
  await file.setInputFiles({name:'broken.wav', mimeType:'audio/wav', buffer:Buffer.from('bad')});
  await page.waitForFunction(() => document.querySelector('#status').textContent.startsWith('Could not read'), null, {timeout:5000});
  const states = await page.evaluate(async () => {
    await probe.synth.close();
    return [...probe.tracks.map(t => t.readyState), ...probe.contexts.map(c => c.state)];
  });
  if (states.join() !== 'ended,closed,closed' || !await record.isEnabled()) throw Error(states.join());
  return states;
}
