import pytest

from src.plot_training import plot_training


def test_plot_training_preserves_history_and_refuses_overwrite(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    history = run / 'history.csv'
    text = 'epoch,train_loss,val_loss,lr\n1,0.1,0.11,0.0002\n50,0.03,0.034,0.0002\n100,0.031,0.033,0.000025\n'
    history.write_text(text)
    (run / 'epoch_0050.pt').touch()
    (run / 'epoch_0100.pt').touch()
    output = tmp_path / 'plots'
    assert plot_training(run, output) == output
    for name in ('training', 'loss_late'):
        for extension in ('png', 'svg'):
            assert (output / f'{name}.{extension}').stat().st_size > 0
    assert history.read_text() == text
    with pytest.raises(FileExistsError):
        plot_training(run, output)
