"""Small Python configuration loader with base-file merging."""
from pathlib import Path
import runpy


class ConfigDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = _wrap(value)

    def copy(self):
        return ConfigDict(self)

    def to_dict(self):
        return {key: value.to_dict() if isinstance(value, ConfigDict) else value
                for key, value in self.items()}


def _wrap(value):
    if isinstance(value, dict):
        return ConfigDict({key: _wrap(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def _merge(base, update):
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict):
            value = dict(value)
            replace = value.pop('_delete_', False)
            if not replace and isinstance(result.get(key), dict):
                value = _merge(result[key], value)
        result[key] = value
    return result


class Config(ConfigDict):
    @classmethod
    def fromfile(cls, filename):
        path = Path(filename).resolve()
        namespace = runpy.run_path(str(path))
        own = {key: value for key, value in namespace.items()
               if not key.startswith('__') and key != '_base_'
               and not hasattr(value, '__spec__')}
        own = {key: value for key, value in own.items()
               if key not in ('math',)}
        base_name = namespace.get('_base_')
        if base_name:
            base = cls.fromfile(path.parent / base_name)
            merged = _merge(base.to_dict(), own)
        else:
            merged = own
        cfg = cls(_wrap(merged))
        cfg.filename = str(path)
        cfg.text = path.read_text(encoding='utf-8')
        return cfg
