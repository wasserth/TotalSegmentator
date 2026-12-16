"""
Make nibabel read and write .nii.gz with isal (Intel ISA-L) instead of zlib: ~2x faster decompression and
~4-8x faster compression. The data is the same, only the compressed bytes differ.

Enabled when totalsegmentator is imported. If isal can not be used (not installed, unexpected nibabel internals,
error when opening a file) a warning is printed once and nibabel's standard gzip handling is used instead.
Set TOTALSEG_DISABLE_ISAL=1 to turn it off.
"""
import os
import sys

_ENV_DISABLE = "TOTALSEG_DISABLE_ISAL"
_ISAL_MAX_LEVEL = 3
_SUPPORTED_ARGS = {"mode", "compresslevel", "mtime", "keep_open"}


def _disabled():
    return os.environ.get(_ENV_DISABLE, "0").lower() in ("1", "true", "yes")


def _fall_back(error):
    """Warn and switch isal off for the rest of this process. Processes started from here inherit the variable, so
    the export workers neither try again nor repeat the warning."""
    hint = " Install it with 'pip install isal'." if isinstance(error, ImportError) else ""
    print(f"WARNING: Could not use isal for faster .nii.gz loading/saving, using standard gzip instead "
          f"({type(error).__name__}: {error}).{hint}", file=sys.stderr)
    os.environ[_ENV_DISABLE] = "1"


def _have_indexed_gzip():
    # nibabel._compression in current nibabel, nibabel.openers in older versions
    return any(getattr(sys.modules.get(name), "HAVE_INDEXED_GZIP", False)
               for name in ("nibabel._compression", "nibabel.openers"))


def enable_isal_for_nibabel():
    """Returns True if nibabel now uses isal for .gz files."""
    if _disabled():
        return False
    patched = []
    try:
        import io
        from isal import igzip
        from nibabel import openers

        class DeterministicIGzipFile(igzip.IGzipFile):
            """isal equivalent of nibabel's DeterministicGzipFile: no filename in the header, mtime 0 by default,
            so the same image always gives the same bytes."""
            def __init__(self, filename, mode="rb", compresslevel=1, mtime=0):
                if "b" not in mode:
                    mode = f"{mode}b"
                fileobj = self.myfileobj = open(filename, mode)
                try:
                    # isal only knows levels 0-3
                    super().__init__(filename="", mode=mode, compresslevel=min(compresslevel, _ISAL_MAX_LEVEL),
                                     fileobj=fileobj, mtime=mtime)
                except BaseException:
                    fileobj.close()
                    raise

        def make_opener(nibabel_open, arg_names):
            def isal_gzip_open(filename, *args, **kwargs):
                params = dict(zip(arg_names, args), **kwargs)
                mode = params.get("mode", "rb")
                # With indexed_gzip nibabel keeps the reader of every image open and leaves the file handles to
                # indexed_gzip, so reading stays with nibabel then.
                if _disabled() or (mode in ("r", "rb") and _have_indexed_gzip()):
                    return nibabel_open(filename, *args, **kwargs)
                try:
                    return DeterministicIGzipFile(filename, mode, params.get("compresslevel", 1),
                                                  params.get("mtime", 0))
                except Exception as e:
                    # If the file itself is the problem (missing, no permission) this raises the same error and
                    # there is nothing to warn about.
                    fileobj = nibabel_open(filename, *args, **kwargs)
                    _fall_back(e)
                    return fileobj
            isal_gzip_open.is_totalseg_isal_opener = True
            return isal_gzip_open

        buf = io.BytesIO()
        with igzip.IGzipFile(fileobj=buf, mode="wb", compresslevel=1, mtime=0) as f:
            f.write(b"totalsegmentator")
        if igzip.decompress(buf.getvalue()) != b"totalsegmentator":
            raise RuntimeError("isal round trip check failed")

        # nib.load/nib.save use ImageOpener, which has its own copy of the map of Opener. Only .gz is replaced
        # (not .mgz), and all maps or none.
        maps = {id(m): m for m in (openers.Opener.compress_ext_map, openers.ImageOpener.compress_ext_map)}.values()
        todo = []
        for m in maps:
            nibabel_open, arg_names = m[".gz"]
            if getattr(nibabel_open, "is_totalseg_isal_opener", False):
                continue
            if "mode" not in arg_names or not set(arg_names) <= _SUPPORTED_ARGS:
                raise RuntimeError(f"unexpected arguments of the nibabel gzip opener: {arg_names}")
            todo.append((m, (nibabel_open, arg_names)))
        for m, original in todo:
            m[".gz"] = (make_opener(*original), original[1])
            patched.append((m, original))
        return True
    except Exception as e:
        for m, original in patched:
            m[".gz"] = original
        _fall_back(e)
        return False
