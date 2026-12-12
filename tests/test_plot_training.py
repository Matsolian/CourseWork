import pytest

import json

from src.plot_training import plot_training, plot_training_comparison


def test_plot_training_preserves_history_and_refuses_overwrite(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    history = run / 'history.csv'
    text = 'epoch,train_loss,val_loss,lr\n1,0.1,0.11,0.0002\n50,0.03,0.034,0.0002\n100,0.031,0.033,0.000025\n'
    history.write_text(text)
    (run / 'epoch_0050.pt').touch()
    (run / 'epoch_0100.pt').touch()
    (run / 'epoch_0100_ema.pt').touch()
    output = tmp_path / 'plots'
    assert plot_training(run, output) == output
    for name in ('training', 'loss_late'):
        for extension in ('png', 'svg'):
            assert (output / f'{name}.{extension}').stat().st_size > 0
    assert history.read_text() == text
    assert (output / 'history.csv').read_text() == text
    metadata = json.loads((output / 'plot_metadata.json').read_text())
    assert metadata['checkpoint_epochs'] == [50, 100]
    assert metadata['smoothing'] is None
    with pytest.raises(FileExistsError):
        plot_training(run, output)


def test_training_comparison_exports_original_curves_and_preserves_runs(tmp_path):
    runs = [tmp_path / name for name in ('control', 'attention')]
    originals = {}
    for run in runs:
        run.mkdir()
        text = 'epoch,train_loss,val_loss,lr,seconds,optimizer_steps\n1,0.2,0.21,0.0002,1,2\n50,0.03,0.04,0.0001,50,100\n'
        (run / 'history.csv').write_text(text)
        originals[run.name] = text
    output = tmp_path / 'comparison'
    assert plot_training_comparison(runs, output) == output
    for name in ('comparison_training', 'comparison_late'):
        for extension in ('png', 'svg'):
            assert (output / f'{name}.{extension}').stat().st_size > 0
    assert 'control' in (output / 'comparison.csv').read_text()
    assert 'attention' in (output / 'comparison.csv').read_text()
    assert all((run / 'history.csv').read_text() == originals[run.name] for run in runs)
    with pytest.raises(FileExistsError):
        plot_training_comparison(runs, output)
