import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Training DDC onset models
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Loading dataset
    """)


@app.cell(hide_code=True)
def _(json):
    # Querying dataset partition splits

    with open('data/partitions.json') as _f:
        partitions = json.load(_f)

    training_paths   = partitions['training']
    test_paths       = partitions['testing']
    validation_paths = partitions['validation']
    return test_paths, training_paths, validation_paths


@app.cell(hide_code=True)
def _(pickle, test_paths, training_paths, validation_paths):
    # Loading refined stepfiles

    def _get_stepfiles(paths):
        files = []
        for _path in paths:
            with open(_path, 'rb') as _f:
                files.append(pickle.load(_f))
        return files


    training_stepfiles   = _get_stepfiles(training_paths)
    test_stepfiles       = _get_stepfiles(test_paths)
    validation_stepfiles = _get_stepfiles(validation_paths)
    return test_stepfiles, training_stepfiles, validation_stepfiles


@app.cell(hide_code=True)
def _(loading, test_paths, training_paths, validation_paths):
    # Loading audio features

    from pathlib import Path

    def _get_feature_path_for(refined_stepfile_path):
        assert str(refined_stepfile_path).endswith(".ssc.bin")
        return Path("data/features") / (Path(Path(refined_stepfile_path).stem).stem + ".feat.bin")

    audio_loader = loading.LoadFeaturesCached()

    training_features = [audio_loader(_get_feature_path_for(path)) for path in training_paths]
    validation_features = [audio_loader(_get_feature_path_for(path)) for path in validation_paths]
    test_features = [audio_loader(_get_feature_path_for(path)) for path in test_paths]
    return test_features, training_features, validation_features


@app.cell
def _(loading, training_features, training_stepfiles):
    UNROLL_SIZE = 100

    training_dataset = loading.ppc.PPC_LSTMOnsetDataset(
        training_stepfiles, training_features, 
        UNROLL_SIZE, transform=loading.MaskAndPaddingTransform(UNROLL_SIZE, skip=1)
    )
    len(training_dataset)
    return (training_dataset,)


@app.cell
def _(DataLoader, training_dataset):
    BATCH_SIZE = 256

    training_loader = DataLoader(training_dataset, batch_size=BATCH_SIZE, shuffle=True)
    return BATCH_SIZE, training_loader


@app.cell(hide_code=True)
def _(mo):
    selected_model_radio = mo.ui.radio(
        options={"Logistic Regression": "logistic", "CNN": "cnn", "CNN-LSTM": "lstm"},
        value='Logistic Regression',
        label="Model architecture selection",
    )

    mo.center(
        selected_model_radio
    )
    return (selected_model_radio,)


@app.cell(hide_code=True)
def _(device, models, selected_model_radio):
    _class = None

    match selected_model_radio.value: 
        case 'logistic': _class = models.ppc.PumpPumpConvolutionLogisticOnset
        case 'cnn': _class = models.ppc.PumpItUpConvolutionCNNOnset
        case 'lstm': _class = models.ppc.PumpItUpConvolutionLSTMOnset

    model = _class(channel_is_last=True).float().to(device)
    model
    return (model,)


@app.cell(hide_code=True)
def _(device, model, torch, training_dataset):
    # Testing with example inputs
    _frames, _difficulties, _y, _mask = training_dataset[0]


    example_input = (torch.tensor(_frames[None, :]).float().to(device), 
                     torch.tensor(_difficulties[None, :]).float().to(device))

    with torch.no_grad():
        _ = model(*example_input)
        print('X shape:', example_input[0].shape)
        print('difficulty:', example_input[1].shape)
    return (example_input,)


@app.cell
def _(model, nn, torch):
    loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    return loss_fn, optimizer


@app.cell
def _(
    BATCH_SIZE,
    device,
    loss_fn,
    mo,
    model,
    optimizer,
    torch,
    training_dataset,
    training_loader,
):
    from math import ceil 

    def train_epoch():
        model.train()

        size = ceil(len(training_dataset) / BATCH_SIZE)

        with mo.status.progress_bar(total=size, title='Training...', remove_on_exit=True) as bar:

            for batch, (frames, difficulties, y, mask) in enumerate(training_loader):
                frames = frames.to(device)
                difficulties = difficulties.float().to(device)
                y = y.float().to(device)
                mask = mask.float().to(device)

                pred = model(frames, difficulties)

                y = torch.flatten(y, start_dim=0, end_dim=1)
                pred = torch.flatten(pred, start_dim=0, end_dim=1)
                mask = torch.flatten(mask, start_dim=0, end_dim=1) 

                loss_per_batch = loss_fn(pred, y)
                loss = torch.mean(loss_per_batch * mask)

                # Backpropagation
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad()

                if batch % 10 == 0:
                    bar.update(increment=10, subtitle=f'Batch {batch}/{size} Loss: {loss.item()}')


    return (train_epoch,)


@app.cell
def _(
    evaluate_validation_per_chart,
    model,
    np,
    should_save_models,
    should_validate_training,
    torch,
    train_epoch,
    training_features,
    training_stepfiles,
    validation_features,
    validation_stepfiles,
):
    def train_epochs(epochs):
        losses = []
        training_losses = []
        best_score = -np.inf

        for epoch in range(epochs):
            train_epoch()

            result = evaluate_validation_per_chart(validation_stepfiles, validation_features)

            losses.append(result)

            print()
            print(f'epoch {epoch+1}/{epochs}. evaluation={result}')

            if result.avg_fscore > best_score and should_save_models.value:
                torch.save(model.state_dict(), f'best_onset_model.pth')
                best_score = result.avg_fscore

            if epoch % 10 == 0 and should_validate_training.value:
                result = evaluate_validation_per_chart(training_stepfiles, training_features)
                training_losses.append(result)
                print(f'epoch {epoch+1}/{epochs}. training evaluation={result}')

        return losses, training_losses

    return (train_epochs,)


@app.cell(hide_code=True)
def _(mo):
    epoch_count_input = mo.ui.number()
    should_save_models = mo.ui.checkbox(label='Save best models')
    should_validate_training = mo.ui.checkbox(label='Validate models in training set sometimes')
    train_button = mo.ui.run_button(label='Train')


    mo.center(
        mo.vstack([
            mo.md('Train epochs'),
            epoch_count_input,
            should_save_models,
            should_validate_training,
            train_button
        ])
    )
    return (
        epoch_count_input,
        should_save_models,
        should_validate_training,
        train_button,
    )


@app.cell(hide_code=True)
def _(epoch_count_input, train_button, train_epochs):
    if train_button.value:
        metrics = train_epochs(epoch_count_input.value)


@app.cell
def _(defaultdict, device, evaluation, loss_fn, mo, model, namedtuple, np):
    FullEvaluation = namedtuple('FullEvaluation', 
                                ['avg_precision',  'avg_recall', 'avg_fscore', 
                                 'avg_loss', 'avg_raw_auc_score', 'avg_aligned_auc_score', 'avg_accuracy', 'avg_best_thresholds'])

    def evaluate_validation_per_chart(stepfiles, file_features):
        chart_count = sum(len(stepfile.charts) for stepfile in stepfiles)

        sum_precision = 0
        sum_recall = 0
        sum_fscore = 0

        sum_mean_loss = 0

        sum_raw_auc = 0
        sum_aligned_auc = 0
        sum_accuracy = 0

        best_thresholds = defaultdict(list)

        model.eval()

        with mo.status.progress_bar(total=chart_count, title='Validating', remove_on_exit=True) as bar:
            for stepfile, features in zip(stepfiles, file_features):

                for chart in stepfile.charts:
                    result = evaluation.measure_onset_performance(model, chart, features, loss_fn, device)

                    sum_precision += result.precision 
                    sum_recall    += result.recall 
                    sum_fscore    += result.fscore

                    sum_mean_loss += result.mean_loss

                    sum_raw_auc += result.raw_auc_score
                    sum_aligned_auc += result.aligned_auc_score
                    sum_accuracy += result.accuracy

                    best_thresholds[chart.difficulty].append(result.threshold_ideal)

                    bar.update()

        return FullEvaluation(sum_precision / chart_count,  sum_recall / chart_count,  sum_fscore / chart_count,
                              sum_mean_loss / chart_count,
                              sum_raw_auc / chart_count, sum_aligned_auc / chart_count,
                              sum_accuracy / chart_count,
                              {difficulty:np.mean(best_thresholds[difficulty]) for difficulty in best_thresholds})

    return (evaluate_validation_per_chart,)


@app.cell(hide_code=True)
def _(mo):
    evaluate_per_difficulty_checkbox = mo.ui.checkbox(label='Evaluate per difficulty')
    evaluate_on_test_set_checkbox = mo.ui.checkbox(label='Evaluate on testing set')
    evaluate_button = mo.ui.run_button(label='Evaluate')

    mo.center(
        mo.vstack([
                mo.md('**Model evaluation**'),
                evaluate_per_difficulty_checkbox,
                evaluate_on_test_set_checkbox,
                evaluate_button, 
        ])
    )
    return (
        evaluate_button,
        evaluate_on_test_set_checkbox,
        evaluate_per_difficulty_checkbox,
    )


@app.cell(hide_code=True)
def _(
    evaluate_button,
    evaluate_on_test_set_checkbox,
    evaluate_per_difficulty_checkbox,
    evaluate_validation_per_chart,
    mo,
    test_features,
    test_stepfiles,
    validation_features,
    validation_stepfiles,
):
    def _get_eval_stepfiles_features():
        if evaluate_on_test_set_checkbox.value:
            print('Evaluating on test set')
            return test_stepfiles, test_features
        else:
            print('Evaluating on validation set')
            return validation_stepfiles, validation_features

    def _evaluate_per_difficulty():
        stepfiles, features = _get_eval_stepfiles_features()

        results = []

        for difficulty in range(1, 26):
            filtered_stepfiles = [stepfile._replace(charts = [chart for chart in stepfile.charts if chart.difficulty == difficulty]) 
                          for stepfile in stepfiles]

            if sum(len(stepfile.charts) for stepfile in filtered_stepfiles) > 0:
                print('Evaluating level', difficulty)
                results.append(evaluate_validation_per_chart(filtered_stepfiles, features)._asdict())

        mo.output.append(results)

    def _evaluate_all():
        stepfiles, features = _get_eval_stepfiles_features()

        mo.output.append(evaluate_validation_per_chart(stepfiles, features)._asdict())

    if evaluate_button.value:
        if evaluate_per_difficulty_checkbox.value:
            _evaluate_per_difficulty()
        else:
            _evaluate_all()


@app.cell(hide_code=True)
def _(mo):
    model_path_input = mo.ui.text(label='Model path')
    overwrite_checkbox = mo.ui.checkbox(label='Overwrite file on save')
    save_button = mo.ui.run_button(label='Save model')
    load_button = mo.ui.run_button(label='Load model')
    onnx_checkbox = mo.ui.checkbox(label='ONNX export/import')

    mo.center(
        mo.hstack([
            mo.vstack([
                mo.md('**Model loading**'),
                model_path_input,
                overwrite_checkbox,
                onnx_checkbox,

                mo.hstack([load_button, save_button])
            ]),

        ])
    )
    return (
        load_button,
        model_path_input,
        onnx_checkbox,
        overwrite_checkbox,
        save_button,
    )


@app.cell(hide_code=True)
def _(
    device,
    example_input,
    load_button,
    model,
    model_path_input,
    onnx_checkbox,
    os,
    overwrite_checkbox,
    save_button,
    torch,
):
    from torch.export import Dim

    def _export_pth(path):
        torch.save(model.state_dict(), path)

    def _export_onnx(path):
        onnx_program = torch.onnx.export(
            model, example_input,
            output_names=['log_scores'],
            dynamic_shapes={'x': {1: Dim("sequence")}, 'difficulty': {}},
            dynamo=True
        )

        print(onnx_program.model.graph.inputs)
    
        onnx_program.save(path)
    
    if save_button.value:
        _path = model_path_input.value or 'onset_model.pth'
        if os.path.exists(_path) and not overwrite_checkbox.value:
            print('Refusing to ovewrite', _path)
        else:
            model.eval()

            if onnx_checkbox.value:
                _export_onnx(_path)
            else:
                _export_pth(_path)
        
            print('Saved model to', _path)

    if load_button.value:
        _path = model_path_input.value or 'onset_model.pth'
        _state = torch.load(_path, weights_only=False, map_location=torch.device(device))
        model.load_state_dict(_state)
        print('Loaded model from', _path)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Testing DDC models with random data
    """)


@app.cell
def _(F, device, models, np, torch):
    # Testing logistic

    sample_logistic_model = models.ppc.PumpPumpConvolutionLogisticOnset(channel_is_last=False).float().to(device)

    logistic_sample_data = torch.tensor(np.random.randn(1, 100, 3, 15, 80)).type(torch.float32).to(device)
    logistic_difficulty_data =F.one_hot(torch.tensor([15]), num_classes=25).type(torch.float32).to(device)

    print(logistic_sample_data.shape, logistic_difficulty_data.shape)
    return (
        logistic_difficulty_data,
        logistic_sample_data,
        sample_logistic_model,
    )


@app.cell
def _(logistic_difficulty_data, logistic_sample_data, sample_logistic_model):
    sample_logistic_model(logistic_sample_data, logistic_difficulty_data)


@app.cell
def _(F, device, models, np, torch):
    # Testing CNN

    sample_cnn_model = models.ppc.PumpItUpConvolutionCNNOnset(channel_is_last=False).float().to(device)

    cnn_sample_data = torch.tensor(np.random.randn(10, 3, 15, 80)).type(torch.float32).to(device)
    cnn_difficulty_data = F.one_hot(torch.tensor([15]).repeat(10), num_classes=25).type(torch.float32).to(device)


    print(cnn_sample_data.shape, cnn_difficulty_data.shape)
    return cnn_difficulty_data, cnn_sample_data, sample_cnn_model


@app.cell
def _(cnn_difficulty_data, cnn_sample_data, sample_cnn_model):
    sample_cnn_model(cnn_sample_data, cnn_difficulty_data)


@app.cell
def _(F, models, np, torch):
    # Testing LSTM

    sample_lstm_model = models.ppc.PumpItUpConvolutionLSTMOnset(channel_is_last=False)

    full_model_data = torch.tensor(np.random.randn(1, 100, 3, 15, 80)).type(torch.float32)

    full_difficulty_data = F.one_hot(torch.tensor([15]), num_classes=25).type(torch.float32)

    print(full_model_data.shape, full_difficulty_data.shape)
    return full_difficulty_data, full_model_data, sample_lstm_model


@app.cell
def _(full_difficulty_data, full_model_data, sample_lstm_model):
    sample_lstm_model(full_model_data, full_difficulty_data)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Appendix
    """)


@app.cell
def _():
    import marimo as mo
    import torch
    import torch.onnx
    import torch.nn as nn
    import torch.nn.functional as F
    import glob
    import pickle
    import numpy as np
    import loading
    import loading.ppc
    import models
    import models.ppc
    import json
    import evaluation
    import os.path
    from collections import namedtuple, defaultdict
    from torch.utils.data import DataLoader

    return (
        DataLoader,
        F,
        defaultdict,
        evaluation,
        json,
        loading,
        mo,
        models,
        namedtuple,
        nn,
        np,
        os,
        pickle,
        torch,
    )


@app.cell(hide_code=True)
def _(torch):
    print('HasCuda:', torch.cuda.is_available())
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return (device,)


if __name__ == "__main__":
    app.run()
