"""The swap points of the inference pipeline: in-memory input tables, the model backend, the output projection and
the member/route record of the diagnostics. Each must give the same predictions as the command line."""
import numpy as np
import polars as pl
import pytest

from conftest import FIXTURE, requires_models, run_inference

pytestmark = requires_models


@pytest.fixture(scope='module')
def setup():
    from outage_forecast.config import Config
    from outage_forecast.inputs import read_inputs
    config = Config.load()
    return config, read_inputs(FIXTURE, config)


@pytest.fixture(scope='module')
def cli_bytes(tmp_path_factory) -> bytes:
    out = tmp_path_factory.mktemp('cli') / 'predictions.csv'
    assert run_inference(FIXTURE, out) == 0
    return out.read_bytes()


def write(frame, path) -> bytes:
    from outage_forecast import output
    output.write(frame, path)
    return path.read_bytes()


def test_forecast_on_tables_in_memory_matches_the_command_line(setup, cli_bytes, tmp_path):
    from outage_forecast.output import COLUMNS, submission
    from outage_forecast.pipeline import forecast
    config, tables = setup
    frame = forecast(tables, config, 'cpu')
    assert write(frame, tmp_path / 'p.csv') == cli_bytes
    assert submission(frame).columns == list(COLUMNS)


def test_a_replacement_model_backend_is_used_for_every_member(setup, cli_bytes, tmp_path):
    from outage_forecast.models.store import ModelStore
    from outage_forecast.pipeline import forecast
    config, tables = setup

    class Recording:
        """Delegates to ModelStore and counts the calls: the shape of any other backend."""
        def __init__(self):
            self.inner, self.device, self.calls = ModelStore(config, 'cpu'), 'cpu', []

        def tree(self, path, x, rounds=None):
            self.calls.append(('tree', path))
            return self.inner.tree(path, x, rounds)

        def gru(self, task, frame, raw, lead_step, leads, q95):
            self.calls.append(('gru', task))
            return self.inner.gru(task, frame, raw, lead_step, leads, q95)

    backend = Recording()
    assert write(forecast(tables, config, 'cpu', models=backend), tmp_path / 'p.csv') == cli_bytes
    called = set(backend.calls)
    assert ('gru', 'task_a') in called and ('gru', 'task_b') in called
    m = config['task_a']['members']
    assert {('tree', m['joint_tree']['path']), ('tree', m['q95']['path'])} <= called
    assert ('tree', config['task_b']['members']['joint_tree']['path']) in called


def test_member_outputs_rebuild_the_main_blend(setup):
    """The recorded members and routes explain every native prediction of the main paths (same arithmetic)."""
    from outage_forecast import diagnostics
    from outage_forecast.pipeline import forecast
    config, tables = setup
    diag = diagnostics.Diagnostics(keep_members=True)
    frame = forecast(tables, config, 'cpu', diag=diag)
    assert diag.error is None
    key = ['county', 'issue', 'lead_minutes']
    a = diag.members['A']
    assert set(a) >= {'gru', 'joint_tree', 'q95'}
    w = {k: v['weight'] for k, v in config['task_a']['members'].items()}
    main = 0
    for name in ('gru', 'joint_tree', 'q95'):
        assert a[name].select(key).equals(diag.routes['A'].select(key))
        main = main + w[name] * a[name]['value'].to_numpy()
    rows = (diag.routes['A']['route'] == 'main').to_numpy()
    assert rows.any()
    native = frame.filter(pl.col('task') == 'A').group_by(key).agg(pl.col('p').first())
    rebuilt = diag.routes['A'].with_columns(pl.Series('rebuilt', np.clip(main, 0, 1))).filter(pl.Series(rows))
    joined = rebuilt.join(native, on=key, how='inner')
    assert joined.height and np.array_equal(joined['rebuilt'].to_numpy(), joined['p'].to_numpy())
    b = diag.members['B']
    assert {'gru', 'joint_tree'} <= set(b) and b['gru']['value'].dtype == pl.Float32


def test_a_diagnostics_collector_holds_one_run_and_reports_the_backend_device(setup):
    from outage_forecast import diagnostics
    from outage_forecast.models.store import ModelStore
    from outage_forecast.pipeline import forecast
    config, tables = setup
    diag = diagnostics.Diagnostics()
    forecast(tables, config, 'auto', models=ModelStore(config, 'cpu'), diag=diag)
    assert diag.extra['device'] == 'cpu'
    with pytest.raises(ValueError):
        forecast(tables, config, 'cpu', diag=diag)
