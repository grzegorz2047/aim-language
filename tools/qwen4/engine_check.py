"""No model. Verify CPU indices, data substitution, per-node barriers and hook exceptions."""
from engine import C, HERE, DLLDIR, _obs, _inspect, _dll, np
dll = C.CDLL(str(HERE / 'engine_check.dll'))
dll.stage.argtypes = _dll.stage.argtypes
dll.synthetic.argtypes = [C.c_char_p, _obs, C.c_void_p]

def synthetic(fail_at=None, replace=True):
    events, errors = [], []
    def hook(event):
        assert event["indices"] == [2, 7, 0, 2], event
        if event["op"] == fail_at:
            raise OSError("test stop")
        if replace:
            return {i: np.full(event["stride"]//4, i+1, "f4").tobytes() for i in set(event["indices"])}

    @_obs
    def cb(ptr):
        try:
            _inspect(ptr.contents, hook, events, dll)
            return 1
        except BaseException as e:
            errors.append(e)
            return 0

    result = np.full(8, np.nan, "f4")
    rc = dll.synthetic(str(DLLDIR).encode(), cb, result.ctypes.data)
    print(rc, [(e["op"], e["indices"]) for e in events], result, flush=True)
    if errors:
        assert rc == -5
        assert events[-1]["op"] == fail_at
        raise errors[0]
    assert rc == 0 and len(events) == 2
    expected = np.repeat([3,8,1,3],2)**2 * 1024 if replace else np.zeros(8)
    np.testing.assert_array_equal(result, expected)

if __name__ == "__main__":
    synthetic()
    for op in ("GET_ROWS", "MUL_MAT_ID"):
        try:
            synthetic(op)
        except OSError as e:
            assert str(e) == "test stop"
        else:
            raise AssertionError("hook failure not propagated")
    synthetic(replace=False)
