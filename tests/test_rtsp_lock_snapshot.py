"""No GDB attach: check bounded typed frame selection and unavailable evidence."""
import runpy
import sys
from types import SimpleNamespace
from pathlib import Path
import pytest


@pytest.fixture
def snapshot(monkeypatch):
    class DebugError(Exception): pass
    state=SimpleNamespace(current=None, restored=False, reads=[], walked=0)
    class Frame:
        def __init__(self,name='gst_rtspsrc_stop',error=False):self.title=name;self.error=error
        def name(self):return self.title
        def read_var(self,name):
            state.reads.append(name)
            if self.error:raise DebugError('optimized out')
            return 42
        def pc(self):return 1234
        def older(self):state.walked+=1;return Frame('unrelated')
    class Thread:
        num=1;ptid=(1,7,0)
        def switch(self):state.current=self;state.restored=True
    original=Thread();state.current=original;state.frame=Frame()
    fake=SimpleNamespace(error=DebugError, selected_thread=lambda:original,
        selected_inferior=lambda:SimpleNamespace(threads=lambda:[original]),newest_frame=lambda:state.frame)
    monkeypatch.setitem(sys.modules,'gdb',fake)
    code=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/rtsp_lock_snapshot.py'),run_name='unit_test')
    # runpy returns a copy; functions retain their defining global namespace.
    namespace=code['capture'].__globals__
    namespace['source_snapshot']=lambda pointer:{'source_pointer':pointer,'source_id':5,'mutex_owner_lwp':8}
    return code,state,Frame


def test_uses_named_source_and_restores_thread(snapshot):
    code,state,_=snapshot
    result=code['capture']()
    assert state.reads==['src'] and state.restored
    assert result[0]['source_id']==5 and result[0]['mutex_owner_lwp']==8


def test_change_state_reads_element_not_guessed_register(snapshot):
    code,state,Frame=snapshot;state.frame=Frame('gst_rtspsrc_change_state.lto_priv.0')
    code['capture']()
    assert state.reads==['element']


def test_optimized_variable_stays_unavailable(snapshot):
    code,state,Frame=snapshot;state.frame=Frame(error=True)
    result=code['capture']()
    assert 'source_id' not in result[0] and result[0]['unavailable']=='DebugError'


def test_frame_scan_is_bounded(snapshot):
    code,state,Frame=snapshot;state.frame=Frame('unrelated')
    assert code['capture']()==[]
    assert state.walked==24
