<script lang="ts">

  import {FFmpeg} from '@ffmpeg/ffmpeg';
  import {toBlobURL} from '@ffmpeg/util';
  
  let errorStatus: string | null = $state(null)

  let files: FileList | null = $state(null);
  let seedInput = $state('42');
  let difficultyInput = $state('16');

  const VALID_DIFFICULTIES = ['2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23'];

  let status = $state('');

	const baseURL = 'https://cdn.jsdelivr.net/npm/@ffmpeg/core-mt@0.12.10/dist/esm';

  const ffmpeg = new FFmpeg();

  let audioElement: HTMLAudioElement | null = $state(null);

  interface RawInput {
    files: FileList | null,
    seed: string,
    difficulty: string,
  }

  interface Input {
    file: File,
    seed: number,
    difficulty: string
  }

  type Result<A, B> = { status: 'ok', value: A } | { status: 'error', message: B };
  function ok<A>(x: A): { status: 'ok', value: A } { return { status: 'ok', value: x }};
  function err<B>(x: B): { status: 'error', message: B } { return { status: 'error', message: x }};

  function validate({files, seed, difficulty}: RawInput): Result<Input, string> {
    if (!VALID_DIFFICULTIES.includes(difficulty)) {
      return err('INVALID DIFFICULTY');
    }

    if (!/\d{1,4}/.test(seedInput)) {
      return err('INVALID SEED');
    }

    if (files == null || files.length == 0) {
      return err('MISSING FILE');
    }

    if (files.length != 1) {
      return err('TOO MANY FILES');
    }

    return ok({
      file: files[0],
      seed: Number.parseInt(seed),
      difficulty: difficulty
    });
  }

  async function loadFFmpeg() {
    if (ffmpeg.loaded) {
      return;
    }

    ffmpeg.on('log', ({message: msg}) => {
      console.log(msg);
    });

    await ffmpeg.load({
      coreURL: await toBlobURL(`${baseURL}/ffmpeg-core.js`, 'text/javascript'),
      wasmURL: await toBlobURL(`${baseURL}/ffmpeg-core.wasm`, 'application/wasm'),
      workerURL: await toBlobURL(`${baseURL}/ffmpeg-core.worker.js`, 'text/javascript'),
    });
  }

  async function convertAudioInput(bytes: Uint8Array): Promise<Uint8Array> {
    await ffmpeg.writeFile('raw_input', bytes);

    await ffmpeg.exec(['-i', 'raw_input', '-b', '128k', 'output.mp3'])

    const data = await ffmpeg.readFile('output.mp3');   

    console.assert(data instanceof Uint8Array, 'ffmpeg.wasm did not return Uint8Array');

    return data as Uint8Array;
  }
  
  async function onSubmit() {
    errorStatus = null;

    let result = validate({ files, difficulty: difficultyInput, seed: seedInput });

    if (result.status == 'error') {
      errorStatus = result.message;
      return;
    }

    const input = result.value;
    const file = input.file;

    status = 'Loading ffmpeg...';
    await loadFFmpeg();
    status = 'ffmpeg loaded!';

    status = 'Reading input file...';
    const bytes = await file.bytes();

    status = 'Running ffmpeg...';
    const data = await convertAudioInput(bytes);

    if (audioElement) {
      const buffer = (data as Uint8Array).buffer;

      const src = URL.createObjectURL(
        new Blob([buffer as BlobPart], {type:'audio/mp3'})
      )

      console.log(audioElement.src);
      audioElement.src = src;

      console.log(buffer.byteLength);
      status = 'Done';
    }
  }
</script>


<h1> Learn it Up - PumpGen </h1>
This is the early access UI page for the Learn it Up chart generation project. Some important things to consider:

<ul>
  <li>This is a very early prototype.</li>
  <li>This is a VERY early prototype.</li>
  <li>Difficulty generation is only approximate.</li>
  <li>Yes, it is THAT slow.</li>
  <li>Yes, it is THAT bad (in this prototype).</li>
  <li>If you get timeouts, try shorter songs.</li>
  <li>Current model version name: Early Despair </li>

  <!--
  <li>Step placement is per-frame, not per-beat</li>
  <li>Step placement is per-frame, not per-beat</li> -->
</ul>

<form onsubmit={async (event) => {event.preventDefault(); await onSubmit();}}>
  <h2> Generate Chart </h2>

  {#if errorStatus != null}
    <p> <strong class="error-text">ERROR:</strong> <strong>{errorStatus}</strong> </p>
  {/if}

  {#if status != ''}
    <p> <strong>{status}</strong> </p>
  {/if}

  <label for="file">Music file:</label>
  <input type="file" id="file" name="file" accept=".mp3" bind:files />

  <div> <small> Max size: 16MB </small> </div>

  <div>
    <label for="difficulty">Chart difficulty</label>

    <select id="difficulty" name="difficulty" bind:value={difficultyInput}>
      <option value="2">S2</option>
      <option value="3">S3</option>
      <option value="4">S4</option>
      <option value="5">S5</option>
      <option value="6">S6</option>
      <option value="7">S7</option>
      <option value="8">S8</option>
      <option value="9">S9</option>
      <option value="10">S10</option>
      <option value="11">S11</option>
      <option value="12">S12</option>
      <option value="13">S13</option>
      <option value="14">S14</option>
      <option value="15">S15</option>
      <option value="16">S16</option>
      <option value="17">S17</option>
      <option value="18">S18</option>
      <option value="19">S19</option>
      <option value="20">S20</option>
      <option value="21">S21</option>
      <option value="22">S22</option>
      <option value="23">S23</option>
    </select>
  </div>

  <div>
    <label for="seed">Seed:</label>
    <input type="number" id="seed" name="seed" min="1" max="9999" bind:value={seedInput} />
  </div>

  <button>Generate</button>

  <audio controls bind:this={audioElement}> </audio>

</form>
