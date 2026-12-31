"""Rozmiar i bajty modelu ONNX bez drugiej kopii wszystkich wag w pamięci.

ByteSize i SerializeToString w bibliotece protobuf kodują cały model naraz. Tutaj
kodujemy go po kawałku, w tej samej kolejności pól. W pamięci jest najwyżej jeden tensor.
"""

try:
    from google.protobuf.unknown_fields import UnknownFieldSet
except ImportError:  # Starszy protobuf.
    def UnknownFieldSet(message):
        return message.UnknownFields()

_TENSOR = {"raw_data": None}
_MODEL = {"graph": {"node": {"attribute": {"t": _TENSOR}}, "initializer": _TENSOR}}


def _varint(value):
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field_size(size):
    """Rozmiar pola o długości size razem ze znacznikiem. Numer pola musi być mniejszy niż 16."""
    return 1 + len(_varint(size)) + size


class _Unusual(Exception):
    """Wiadomości nie da się złożyć ze znanych pól."""


def has_unknown(message):
    """Czy sama wiadomość, bez zagnieżdżonych, ma pola spoza opisu formatu."""
    return len(UnknownFieldSet(message)) > 0


def copy_fields(target, source, skip=()):
    for field, value in source.ListFields():
        if field.name not in skip:
            _copy(target, field, value)


def _copy(target, field, value):
    if hasattr(value, "extend"):
        getattr(target, field.name).extend(value)
    elif hasattr(value, "CopyFrom"):
        getattr(target, field.name).CopyFrom(value)
    elif field.type == field.TYPE_STRING and isinstance(value, bytes):
        # Niepoprawny UTF-8. Przepisz go bez zmian, bo o odmowie decyduje checker.
        target.MergeFromString(_varint(field.number << 3 | 2) + _varint(len(value)) + value)
    else:
        setattr(target, field.name, value)


def _plan(message, tree):
    """Zwróć rozmiar i części. Część to gotowe bajty albo tensor, którego raw_data odczytamy później."""
    if has_unknown(message):
        raise _Unusual
    size, parts, plain = 0, [], type(message)()

    def add(data):
        nonlocal size
        size += len(data)
        parts.append(data)

    for field, value in message.ListFields():
        if field.name not in tree:
            _copy(plain, field, value)
            continue
        add(plain.SerializeToString())
        plain.Clear()
        tag = bytes([field.number << 3 | 2])
        if field.name == "raw_data":
            add(tag + _varint(len(value)))
            size += len(value)
            parts.append(message)
            continue
        for item in value if hasattr(value, "extend") else (value,):
            if field.name == "node" and item.op_type != "Constant":
                data = item.SerializeToString()
                add(tag + _varint(len(data)) + data)
                continue
            length, inner = _plan(item, tree[field.name])
            add(tag + _varint(length))
            size += length
            parts += inner
    add(plain.SerializeToString())
    return size, parts


def model_size(model):
    """To samo co model.ByteSize()."""
    try:
        return _plan(model, _MODEL)[0]
    except (_Unusual, UnicodeDecodeError):
        # Nieznane pola też liczą się do limitu. Uszkodzoną nazwę odrzucą dalsze kontrole.
        return model.ByteSize()


def same_bytes(model, data):
    """Porównaj wszystkie bajty model.SerializeToString() z data."""
    try:
        size, parts = _plan(model, _MODEL)
    except (_Unusual, UnicodeDecodeError):
        return model.SerializeToString() == data
    if size != len(data):
        return False
    view, start = memoryview(data), 0
    for part in parts:
        if not isinstance(part, bytes):
            part = part.raw_data
        if view[start:start + len(part)] != part:
            return False
        start += len(part)
    return start == len(data)


def tensor_size(tensor, data):
    """Rozmiar tensora po dodaniu do niego raw_data o długości data. Zero nic nie dodaje."""
    return tensor.ByteSize() + (_field_size(data) if data else 0)


def constant_size(node, data):
    """Rozmiar węzła Constant po dodaniu do jego tensora raw_data o długości data."""
    attr, = node.attribute
    grown = attr.ByteSize() - _field_size(attr.t.ByteSize()) + _field_size(tensor_size(attr.t, data))
    return node.ByteSize() - _field_size(attr.ByteSize()) + _field_size(grown)
