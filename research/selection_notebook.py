import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Training Learn it Up DDC selection models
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


@app.cell
def _():
    UNROLL = 100
    BATCH_SIZE = 64
    return BATCH_SIZE, UNROLL


@app.cell(hide_code=True)
def _(mo):
    delta_checkbox = mo.ui.checkbox(label='Delta time features')
    difficulty_checkbox = mo.ui.checkbox(label='Difficulty features')

    mo.center(
        mo.vstack([
            mo.md('**Feature configuration**'),
            delta_checkbox,
            difficulty_checkbox
        ])
    )
    return delta_checkbox, difficulty_checkbox


@app.cell(hide_code=True)
def _(delta_checkbox, difficulty_checkbox, loading):
    # Preparing extra features

    extra_feature_count = delta_checkbox.value * 3 + difficulty_checkbox.value * 25 

    extra_feature_transform =  loading.ppc.PPC_SelectionLSTMDataset.MergeExtraFeaturesTransform(
            delta=delta_checkbox.value,
            difficulty=difficulty_checkbox.value
    )

    print('Using', extra_feature_count, 'extra features.')
    return extra_feature_count, extra_feature_transform


@app.cell
def _(UNROLL, extra_feature_transform, loading, training_stepfiles):
    # Creating dataset

    _transform = loading.compose([extra_feature_transform, loading.MaskAndPaddingTransform(UNROLL) ])

    training_dataset = loading.ppc.PPC_SelectionLSTMDataset(training_stepfiles, unroll_length=UNROLL,
                                                                       transform=_transform)
    print('Dataset item count:', len(training_dataset))
    return (training_dataset,)


@app.cell
def _(BATCH_SIZE, DataLoader, training_dataset):
    training_loader =  DataLoader(training_dataset, batch_size=BATCH_SIZE, shuffle=True)
    return (training_loader,)


@app.cell
def _(device, extra_feature_count, models):
    # Creating model instance

    selection_model = models.ppc.PumpItUpConvolutionSelectionLSTM(
        settings=models.ppc.PumpItUpConvolutionSelectionLSTM.Settings(
            extra_features=extra_feature_count
        )
    ).float().to(device)
    selection_model
    return (selection_model,)


@app.cell(hide_code=True)
def _(device, extra_feature_count, selection_model, torch, training_dataset):
    # Verifying consistency

    _x, _extra, _y, _mask = training_dataset[0]

    assert _extra.shape[1] == extra_feature_count

    example_input = (torch.tensor(_x[None, :]).float().to(device), torch.tensor(_extra[None, :]).float().to(device))

    _a, example_state = selection_model(*example_input, return_state=True)
    _c, _d = selection_model(*example_input, initial_state=example_state, return_state=True)
    return example_input, example_state


@app.cell
def _(nn, selection_model, torch):
    # reduction=none is because we want the loss funciton to spit the loss for each element of the input sequence, 
    # so we can apply the mask due to shorter sequences
    loss_fn = nn.CrossEntropyLoss(reduction='none')
    optimizer = torch.optim.Adam(selection_model.parameters(), lr=0.001, weight_decay=1e-4)
    return loss_fn, optimizer


@app.cell
def _(
    BATCH_SIZE,
    device,
    loss_fn,
    mo,
    optimizer,
    selection_model,
    torch,
    training_dataset,
    training_loader,
):
    from math import ceil 

    def train_epoch():
        selection_model.train()

        size = ceil(len(training_dataset) / BATCH_SIZE)

        with mo.status.progress_bar(total=size, title='Training...', remove_on_exit=True) as bar:

            for batch, (x, deltas, y, mask) in enumerate(training_loader):
                batch_size = x.shape[0]

                x = x.float().to(device)
                deltas = deltas.float().to(device)
                mask = mask.float().to(device)
                y = y.to(device)

                pred = selection_model(x, deltas)

                y = torch.flatten(y, start_dim=0, end_dim=1)
                pred = torch.flatten(pred, start_dim=0, end_dim=1)
                mask = torch.flatten(mask, start_dim=0, end_dim=1)

                loss_per_batch = loss_fn(pred, y)
                loss = torch.mean(loss_per_batch * mask)

                loss.backward()

                #torch.nn.utils.clip_grad_norm_(cnn_model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad()

                bar.update(subtitle=f'Batch {batch}/{size} Loss: {loss.item()}')

    return (train_epoch,)


@app.cell
def _(
    evaluate_validation_per_chart,
    np,
    selection_model,
    should_save_models,
    should_validate_training,
    torch,
    train_epoch,
    training_stepfiles,
):
    def train_epochs(epochs):
        losses = []
        training_losses = []
        best_score = -np.inf

        for epoch in range(epochs):
            train_epoch()

            result = evaluate_validation_per_chart()

            losses.append(result)

            print()
            print(f'epoch {epoch+1}/{epochs}. evaluation={result}')

            if result.avg_accuracy > best_score and should_save_models.value:
                torch.save(selection_model.state_dict(), f'best_selection_model.pth')
                best_score = result.avg_accuracy

            if epoch % 10 == 0 and should_validate_training.value:
                result = evaluate_validation_per_chart(training_stepfiles)
                training_losses.append(result)
                print(f'epoch {epoch+1}/{epochs}. training evaluation={result}')

        return losses, training_losses

    return (train_epochs,)


@app.cell(hide_code=True)
def _(mo):
    should_train = mo.ui.run_button(label='Run')
    should_save_models = mo.ui.checkbox(label='Save best models')
    should_validate_training = mo.ui.checkbox(label='Validate models in training set sometimes')

    epoch_count = mo.ui.number()

    mo.center(
        mo.vstack([
            mo.md('Train epochs'),
            epoch_count,
            should_save_models,
            should_validate_training,
            should_train    
        ])
    )
    return (
        epoch_count,
        should_save_models,
        should_train,
        should_validate_training,
    )


@app.cell(hide_code=True)
def _(epoch_count, should_train, train_epochs):
    if should_train.value:
        train_epochs(epoch_count.value)


@app.cell
def _(
    device,
    evaluation,
    extra_feature_transform,
    loss_fn,
    mo,
    namedtuple,
    np,
    selection_model,
    validation_stepfiles,
):
    FullStepEvaluation = namedtuple('FullStepEvaluation', 
                                ['avg_loss', 'avg_accuracy', 'avg_scaled_matrix'])

    def evaluate_validation_per_chart(stepfiles=validation_stepfiles):
        chart_count = sum(len(stepfile.charts) for stepfile in stepfiles)

        sum_mean_loss = 0
        sum_accuracy = 0
        sum_matrix = np.zeros((5, 5))

        selection_model.eval()

        with mo.status.progress_bar(total=chart_count, title='Validating', remove_on_exit=True) as bar:
            for stepfile in stepfiles:
                for chart in stepfile.charts:
                    result = evaluation.measure_selection_performance(selection_model, chart, loss_fn, extra_feature_transform, device)

                    sum_mean_loss += result.mean_loss
                    sum_accuracy += result.accuracy
                    sum_matrix += result.confusion_matrix / np.sum(result.confusion_matrix) 

                    bar.update()

        return FullStepEvaluation(sum_mean_loss / chart_count, 
                                  sum_accuracy / chart_count, 
                                  sum_matrix / chart_count)

    return (evaluate_validation_per_chart,)


@app.cell(hide_code=True)
def _(mo):
    save_button = mo.ui.run_button(label='Save model')
    load_button = mo.ui.run_button(label='Load model')
    overwrite_checkbox = mo.ui.checkbox(label='Overwrite file on save')
    onnx_checkbox = mo.ui.checkbox(label='ONNX export')

    model_path_input = mo.ui.text(label='Model path', value='selection_model.pth')

    mo.center(
        mo.vstack([
            mo.md('**Save/Load model**'),

            model_path_input,
            overwrite_checkbox,
            onnx_checkbox,

            mo.hstack([save_button, load_button])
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
    example_state,
    load_button,
    model_path_input,
    onnx_checkbox,
    os,
    overwrite_checkbox,
    save_button,
    selection_model,
    torch,
):
    from torch.export import Dim

    def _save_pth(path):
        torch.save(selection_model.state_dict(), path)

    def _save_onnx(path):
        selection_model.eval()
        onnx_program = torch.onnx.export(
            selection_model, 
            example_input,
            kwargs={'return_state':True, 'initial_state':example_state},
            output_names=['log_scores', 'state_0', 'state_1'],
            dynamic_shapes={'x': {1: Dim.AUTO}, 'extra': {1: Dim.AUTO}, 'return_state': None, 'initial_state': (None, None)},
            dynamo=True
        )
        print(onnx_program.model.graph.inputs)
        onnx_program.save(path)
    
    def _save_model():
        path = model_path_input.value 
        if not overwrite_checkbox.value and os.path.exists(path):
            print('Refusing to overwrite file', path)
            return

        if onnx_checkbox.value:
            _save_onnx(path)
        else:
            _save_pth(path)
        print('Saved model to', path)

    def _load_model():
        path = model_path_input.value 
        state = torch.load(path, weights_only=False, map_location=torch.device(device))
        selection_model.load_state_dict(state)
        print('Loaded from', path)
    
    if save_button.value:
        _save_model()

    if load_button.value:
        _load_model()


@app.cell(hide_code=True)
def _(mo):
    evaluate_button = mo.ui.run_button(label='Evaluate model')
    evaluate_per_difficulty_checkbox = mo.ui.checkbox(label='Evaluate per difficulty')
    evaluate_on_test_set_checkbox = mo.ui.checkbox(label='Evaluate in testing set')

    mo.center(
        mo.vstack([
            mo.md('**Model Evaluation**'),
            evaluate_per_difficulty_checkbox,
            evaluate_on_test_set_checkbox,
            evaluate_button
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
    test_stepfiles,
    validation_stepfiles,
):
    def _get_eval_stepfiles_features():
        if evaluate_on_test_set_checkbox.value:
            print('Evaluating on test set')
            return test_stepfiles
        else:
            print('Evaluating on validation set')
            return validation_stepfiles

    def _evaluate_per_difficulty():
        stepfiles = _get_eval_stepfiles_features()

        results = []

        for difficulty in range(1, 26):
            filtered_stepfiles = [stepfile._replace(charts = [chart for chart in stepfile.charts if chart.difficulty == difficulty]) 
                          for stepfile in stepfiles]

            if sum(len(stepfile.charts) for stepfile in filtered_stepfiles) > 0:
                value = evaluate_validation_per_chart(filtered_stepfiles)._asdict() 
                value['difficulty'] = difficulty
                results.append(value)

        mo.output.append(results)

        global evaluation_results
        evaluation_results = results

    evaluation_results = None

    def _evaluate_all():
        stepfiles = _get_eval_stepfiles_features()

        results = evaluate_validation_per_chart(stepfiles)._asdict()

        mo.output.append(results)

        global evaluation_results
        evaluation_results = results

    if evaluate_button.value:
        if evaluate_per_difficulty_checkbox.value:
            _evaluate_per_difficulty()
        else:
            _evaluate_all()
    return (evaluation_results,)


@app.cell(hide_code=True)
def _(evaluate_per_difficulty_checkbox, evaluation, evaluation_results, np):
    ## Difficulty-Accuracy correlation

    def correlation(a, b):
        covariance = np.mean((a - np.mean(a)) * (b - np.mean(b)))
        return covariance / (np.std(a) * np.std(b))

    if evaluation_results is not None: 
        if evaluate_per_difficulty_checkbox.value:
            _difficulties = np.array([entry['difficulty'] for entry in evaluation_results])
            _accuracies = np.array([entry['avg_accuracy'] for entry in evaluation_results])

            _correlation = correlation(_difficulties, _accuracies)

            print('Difficulty-accuracy-correlation:', _correlation)
        else:
            _precisions, _recalls, _f1s = evaluation.selection_confusion_matrix_to_class_stats(evaluation_results['avg_scaled_matrix'])
            print('Precisions:', _precisions)
            print('Recalls:', _recalls)
            print('F1s:', _f1s)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Testing DDC models with random data
    """)


@app.cell
def _(device, np, torch):
    step_data = torch.tensor(np.random.rand(20, 10, 5, 4) > 0.5).float().to(device)
    step_data.shape
    return (step_data,)


@app.cell
def _(device, extra_feature_count, np, torch):
    extra_data = torch.tensor(np.random.rand(20, 10, extra_feature_count)).float().to(device)
    extra_data.shape
    return (extra_data,)


@app.cell
def _(extra_data, selection_model, step_data):
    selection_model(step_data, extra_data)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Appendix
    """)


@app.cell
def _():
    import marimo as mo
    import torch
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
    import os
    import torch.onnx
    from collections import namedtuple
    from torch.utils.data import DataLoader

    return (
        DataLoader,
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
