"""Проверки условий сравнения, не зависящие от нейросетей."""

# Архитектура, ширина, расписание и наличие условия класса сюда не входят:
# это исследуемые факторы. Их нельзя менять одновременно и приписывать эффект одному.
CONTROL_FIELDS = ('seed', 'batch_size', 'epochs', 'lr', 'patience',
                  'diffusion_steps', 'workers', 'max_hours', 'data_root', 'early_stopping',
                  'class_ids', 'scheduler_min_lr')


def control_differences(configs):
    """Сравниваем конфиги реальных запусков, а не сегодняшние шаблоны configs/."""
    differences = {}
    for field in CONTROL_FIELDS:
        default = {'early_stopping': True, 'scheduler_min_lr': 0.}.get(field)
        values = {name: config.get(field, default) for name, config in configs.items()}
        if len({str(value) for value in values.values()}) > 1:
            differences[field] = values
    return differences


def require_same_controls(configs):
    differences = control_differences(configs)
    if differences:
        details = '; '.join(f'{field}: {values}' for field, values in differences.items())
        raise ValueError('Некорректное контролируемое сравнение: различаются условия обучения. '
                         + details + '. Не меняй старые логи: нужен новый согласованный запуск.')
