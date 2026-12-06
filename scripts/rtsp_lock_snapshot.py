"""Read-only GDB extension: exact-build RTSP stream-lock ownership, no URI data."""
import json
import re
import gdb


def source_snapshot(pointer):
    """Read only the selected source identity, command flags and one lock."""
    pointer = pointer.cast(gdb.lookup_type('GstRTSPSrc').pointer())
    src = pointer.dereference()
    obj = pointer.cast(gdb.lookup_type('GstObject').pointer()).dereference()
    name_addr = int(obj['name'])
    name = bytes(gdb.selected_inferior().read_memory(name_addr, 32)).split(b'\0', 1)[0].decode('ascii')
    match = re.fullmatch(r'src_elem([0-5])', name)
    if not match:
        raise RuntimeError('UNRECOGNIZED_SOURCE_NAME')
    rec = src['stream_rec_lock']
    native = rec['p'].cast(gdb.lookup_type('pthread_mutex_t').pointer())
    if int(native) == 0:
        raise RuntimeError('STREAM_MUTEX_UNINITIALIZED')
    mutex = native.dereference()['__data']
    owner = int(mutex['__owner'])
    owner_threads = [t.num for t in gdb.selected_inferior().threads() if t.ptid[1] == owner]
    index = int(match.group(1))
    return dict(source_pointer=hex(int(pointer)), element_name=name, source_id=index,
                camera_id='CAM-%02d' % (index + 1),
                stream_lock_address=hex(int(rec.address)), pthread_mutex_address=hex(int(native)),
                mutex_owner_lwp=owner, owner_gdb_threads=owner_threads,
                mutex_kind=int(mutex['__kind']), recursive_count=int(mutex['__count']),
                state=int(src['state']), pending_cmd=int(src['pending_cmd']),
                busy_cmd=int(src['busy_cmd']), task_pointer=hex(int(src['task'])),
                connected=bool(src['conninfo']['connected']), flushing=bool(src['conninfo']['flushing']))


def capture():
    original = gdb.selected_thread()
    records = []
    try:
        for thread in gdb.selected_inferior().threads():
            thread.switch()
            frame = gdb.newest_frame()
            for _ in range(24):
                if frame is None:
                    break
                name = frame.name() or ''
                if name.startswith(('gst_rtspsrc_stop', 'gst_rtspsrc_change_state', 'gst_rtspsrc_thread')):
                    try:
                        # Matching DWARF resolves src/element; never guess a
                        # source from a register or a task's display name.
                        variable = 'element' if name.startswith('gst_rtspsrc_change_state') else 'src'
                        pointer = frame.read_var(variable)
                        record = source_snapshot(pointer)
                        record.update(waiter_gdb_thread=thread.num, thread_lwp=thread.ptid[1],
                                      function=name, pc=hex(frame.pc()))
                        records.append(record)
                    except (gdb.error, ValueError, RuntimeError, UnicodeError) as error:
                        records.append(dict(thread_lwp=thread.ptid[1], function=name,
                                            unavailable=type(error).__name__))
                    break
                frame = frame.older()
    finally:
        if original is not None:
            original.switch()
    print('SIX_RTSP_LOCK_SNAPSHOT ' + json.dumps(records, sort_keys=True))
    return records


if __name__ == '__main__':
    capture()
