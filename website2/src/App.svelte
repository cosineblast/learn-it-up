<script lang="ts">
  import { AudioFeatureLoader, FFmpegWrapper }  from './audio';
  import ort from 'onnxruntime-web';
  import * as core from './core';

  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@dev/dist/';
  
  let errorStatusState: string | null = $state(null)

  let filesState: FileList | null = $state(null);
  let seedState = $state('42');
  let difficultyState = $state('16');

  let generatingState:
    'idle' | 'generating' |
    {
      type: 'done',
      stepfileURL: string,
      stepfileFilename: string,
      audioURL: string,
      audioFilename: string
    } = $state('idle');

  let statusState = $state('');

  const ffmpeg = new FFmpegWrapper();

  const featureLoader = new AudioFeatureLoader();

  async function onSubmit() {

    try {
      await submit();
    } catch (error) {
      console.error(error);
      errorStatusState = "Generator crashed, chart generation failed :(";
    }
  }

  let onsetModel = new core.Cache<ort.InferenceSession>();
  let selectionModel = new core.Cache<ort.InferenceSession>();
  let thresholdsCache = new core.Cache<Map<string, number>>();

  async function submit() {
    generatingState = 'generating';

    const result = await core.submit({
      fetchOnsetModel: async () => {
        const session = await onsetModel.getOrRun(() => ort.InferenceSession.create('/website_onset_model.onnx'));
        return core.ortOnsetModelFn(session)
      },
      fetchSelectionModel: async () => {
        const session = await selectionModel.getOrRun(() => ort.InferenceSession.create('/website_selection_model.onnx'));
        return core.ortSelectionModelFn(session);
      },
      fetchThresholds: async () =>  {
        const thresholds = await thresholdsCache.getOrRun(() => fetch('/thresholds.json').then(it => it.json()).then(it => new Map(Object.entries(it))));
        // TODO: zod

        console.log({thresholds});
        return thresholds;
      },
      setStatus: (value) => statusState = value,
      prepareFFmpeg: () => ffmpeg.load(),
      runFFmpeg: async (bytes) => ffmpeg.convertAudioInput(bytes),
      loadFeatures: (bytes, onUpdate) => featureLoader.run(bytes, onUpdate)
    },
    {
      files: filesState,
      seed: seedState,
      difficulty: difficultyState
    })


    if (result.type == 'error') {
      errorStatusState = result.errorStatus;
      generatingState = 'idle';
    } else {
      const stepfileURL = URL.createObjectURL(new Blob([result.stepfile], {type: 'plain/text'}));
      const audioURL = URL.createObjectURL(new Blob([result.newAudio], {type: 'audio/mpeg'}))

      console.log(result.newAudio.length);

      generatingState = {
        type: 'done',
        stepfileURL,
        stepfileFilename: result.filename,
        audioURL,
        audioFilename: result.newAudioFilename
      };
    }
  }

</script>


<h1> Learn it Up - PumpGen </h1>
This is the browser build of the Learn it Up chart generation project. Some important things to consider:

<ul>
  <li>This is a very early prototype.</li>
  <li>This is a VERY early prototype.</li>
  <li>Difficulty generation is only approximate.</li>
  <li>Yes, it is THAT slow.</li>
  <li>Yes, it is THAT bad (in this prototype).</li>
  <li>If your browser crashes, try shorter songs :P</li>
  <li>Current model name: slopump V0.0 </li>
</ul>

<div class="form" onsubmit={async (event) => {event.preventDefault(); await onSubmit();}}>
  <h2> Generate Chart </h2>

  {#if errorStatusState != null}
    <p> <strong class="error-text">ERROR:</strong> <strong>{errorStatusState}</strong> </p>
  {/if}

  {#if statusState != ''}
    <p> <strong>{statusState}</strong> </p>
  {/if}

  <label for="file">Music file:</label>
  <input type="file" id="file" name="file" accept=".mp3,.m4a,.ogg" bind:files={filesState} />

  <div> <small> Max size: be reasonable. Max duration: 3 minutes </small> </div>

  <div>
    <label for="difficulty">Chart difficulty</label>

    <select id="difficulty" name="difficulty" bind:value={difficultyState}>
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

  <button disabled={generatingState == 'generating'} onclick={() => onSubmit()}>Generate</button>

  {#if generatingState != 'idle' && generatingState != 'generating'}
    <div>
      <a href={generatingState.stepfileURL} download={generatingState.stepfileFilename}>Download .ssc</a>
    </div>
    <div>
      <a href={generatingState.audioURL} download={generatingState.audioFilename}>Download processed .mp3</a>
    </div>
  {/if}

</div>
