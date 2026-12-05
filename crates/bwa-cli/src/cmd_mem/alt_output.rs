//! Reservation of an active ALT sidecar that the loader found absent.

use std::{
    ffi::OsStr,
    io,
    path::{Path, PathBuf},
};

use super::same_file;

pub(super) fn same_missing_entry(output: &Path, sidecar: &Path) -> io::Result<bool> {
    let output = final_target(output)?;
    let sidecar = final_target(sidecar)?;
    if output == sidecar {
        return Ok(true);
    }
    let (Some(output_name), Some(sidecar_name)) = (output.file_name(), sidecar.file_name()) else {
        return Ok(false);
    };
    if output_name != sidecar_name && !could_alias(output_name, sidecar_name)? {
        return Ok(false);
    }
    let output_parent = parent(&output);
    let sidecar_parent = parent(&sidecar);
    let Some(output_meta) = existing_metadata(output_parent)? else {
        return Ok(false);
    };
    let Some(sidecar_meta) = existing_metadata(sidecar_parent)? else {
        return Ok(false);
    };
    if !same_file(output_parent, &output_meta, sidecar_parent, &sidecar_meta)? {
        return Ok(false);
    }
    if output_name == sidecar_name {
        return Ok(true);
    }
    directory_equates(output_parent, output_name, sidecar_name)
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn existing_metadata(path: &Path) -> io::Result<Option<std::fs::Metadata>> {
    match std::fs::metadata(path) {
        Ok(meta) => Ok(Some(meta)),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

/// Canonicalization stops at a missing referent. Resolve final links explicitly instead.
fn final_target(path: &Path) -> io::Result<PathBuf> {
    let mut path = std::path::absolute(path)?;
    for followed in 0..=40 {
        #[cfg(windows)]
        normalize_windows_filename(&mut path)?;
        match std::fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                if followed == 40 {
                    return Err(io::Error::other(format!(
                        "too many symlinks in {}",
                        path.display()
                    )));
                }
                let target = std::fs::read_link(&path)?;
                path = if target.is_absolute() {
                    target
                } else {
                    // Resolve the link's real parent before interpreting relative targets and `..`.
                    parent(&path).canonicalize()?.join(target)
                };
            }
            Ok(_) => return Ok(path),
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(path),
            Err(err) => return Err(err),
        }
    }
    unreachable!("the final iteration either resolves the name or refuses another link")
}

#[cfg(windows)]
fn normalize_windows_filename(path: &mut PathBuf) -> io::Result<()> {
    use std::{
        ffi::OsString,
        os::windows::ffi::{OsStrExt, OsStringExt},
        path::Component,
    };

    let verbatim = matches!(
        path.components().next(),
        Some(Component::Prefix(prefix)) if prefix.kind().is_verbatim()
    );
    if let Some(name) = path.file_name() {
        let wide: Vec<_> = name.encode_wide().collect();
        let trailing_punctuation = |c| c == u16::from(b'.') || c == u16::from(b' ');
        // A stream write can create its base file, including with verbatim paths.
        // Verbatim paths address trailing dots and spaces literally.
        if let Some(end) = wide.iter().position(|&c| c == u16::from(b':')) {
            if end != 0 {
                let base = OsString::from_wide(&wide[..end]);
                if !verbatim && trailing_punctuation(wide[end - 1]) {
                    // Punctuation before the stream separator belongs to the base name.
                    // Use a verbatim parent so querying the base alone keeps that spelling.
                    match parent(path).canonicalize() {
                        Ok(parent) => *path = parent.join(base),
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                        Err(err) => return Err(err),
                    }
                } else {
                    path.set_file_name(base);
                }
            }
        } else if !verbatim {
            let end = wide
                .iter()
                .rposition(|&c| !trailing_punctuation(c))
                .map_or(0, |i| i + 1);
            if end != 0 && end != wide.len() {
                path.set_file_name(OsString::from_wide(&wide[..end]));
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn could_alias(left: &OsStr, right: &OsStr) -> io::Result<bool> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Globalization::{CompareStringOrdinal, CSTR_EQUAL};

    let left: Vec<_> = left.encode_wide().collect();
    let right: Vec<_> = right.encode_wide().collect();
    let length =
        |len| i32::try_from(len).map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err));
    let left_len = length(left.len())?;
    let right_len = length(right.len())?;
    // SAFETY: both UTF-16 buffers contain at least the supplied number of code units.
    let result =
        unsafe { CompareStringOrdinal(left.as_ptr(), left_len, right.as_ptr(), right_len, 1) };
    if result == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(result == CSTR_EQUAL)
}

#[cfg(windows)]
fn directory_equates(path: &Path, _left: &OsStr, _right: &OsStr) -> io::Result<bool> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        FileCaseSensitiveInfo, GetFileInformationByHandleEx, FILE_CASE_SENSITIVE_INFO,
        FILE_FLAG_BACKUP_SEMANTICS, FILE_READ_ATTRIBUTES,
    };
    use windows_sys::Win32::System::SystemServices::FILE_CS_FLAG_CASE_SENSITIVE_DIR;

    let directory = std::fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    let mut info = FILE_CASE_SENSITIVE_INFO::default();
    // SAFETY: the live directory handle and writable buffer match FileCaseSensitiveInfo.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            directory.as_raw_handle(),
            FileCaseSensitiveInfo,
            (&mut info as *mut FILE_CASE_SENSITIVE_INFO).cast(),
            std::mem::size_of::<FILE_CASE_SENSITIVE_INFO>() as u32,
        )
    };
    if ok != 0 {
        return Ok(info.Flags & FILE_CS_FLAG_CASE_SENSITIVE_DIR == 0);
    }
    let err = io::Error::last_os_error();
    if super::windows_unsupported_info(&err) {
        // Reserve near-case aliases conservatively when the volume or OS lacks this query.
        Ok(true)
    } else {
        Err(err)
    }
}

#[cfg(unix)]
fn both_ascii(left: &OsStr, right: &OsStr) -> bool {
    left.as_encoded_bytes().is_ascii() && right.as_encoded_bytes().is_ascii()
}

#[cfg(unix)]
fn could_alias(left: &OsStr, right: &OsStr) -> io::Result<bool> {
    // Different terminal ASCII letters are distinct under normalization and casefolding.
    // This covers ordinary output extensions even with non-ASCII names.
    let distinct_suffix = left
        .as_encoded_bytes()
        .iter()
        .rev()
        .zip(right.as_encoded_bytes().iter().rev())
        .take_while(|(left, right)| left.is_ascii_alphabetic() && right.is_ascii_alphabetic())
        .any(|(left, right)| !left.eq_ignore_ascii_case(right));
    if distinct_suffix {
        return Ok(false);
    }
    Ok(!both_ascii(left, right) || left.eq_ignore_ascii_case(right))
}

#[cfg(unix)]
fn compare_using_ann(parent: &Path, left: &OsStr, right: &OsStr) -> io::Result<bool> {
    use std::{
        ffi::OsString,
        os::unix::ffi::{OsStrExt, OsStringExt},
    };

    // Keep the stem and the case of each extension letter. An existing ANN entry lets
    // the same directory compare an otherwise absent ALT spelling without creating it.
    let ann_name = |name: &OsStr| {
        let bytes = name.as_bytes();
        let (stem, suffix) = bytes.split_at(bytes.len().checked_sub(4)?);
        if !suffix.eq_ignore_ascii_case(b".alt") {
            return None;
        }
        let mut witness = stem.to_vec();
        witness.extend(b".ann".iter().zip(suffix).map(|(&letter, style)| {
            if style.is_ascii_uppercase() {
                letter.to_ascii_uppercase()
            } else {
                letter
            }
        }));
        Some(parent.join(OsString::from_vec(witness)))
    };
    let (Some(left), Some(right)) = (ann_name(left), ann_name(right)) else {
        return Ok(true);
    };
    let exists = |path| match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    };
    if !exists(right)? {
        // A redirected ALT target may have no corresponding ANN file.
        return Ok(true);
    }
    // Two existing spellings do not prove that misses use case-sensitive lookup.
    exists(left)
}

#[cfg(target_os = "macos")]
fn directory_equates(path: &Path, left: &OsStr, right: &OsStr) -> io::Result<bool> {
    use std::os::unix::ffi::OsStrExt;

    if !both_ascii(left, right) {
        return compare_using_ann(path, left, right);
    }
    let path = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: path is a NUL-terminated string for an existing directory.
    // If the filesystem cannot describe its case mode, reserve ASCII case variants conservatively.
    Ok(unsafe { libc::pathconf(path.as_ptr(), libc::_PC_CASE_SENSITIVE) } <= 0)
}

#[cfg(target_os = "linux")]
fn directory_equates(path: &Path, left: &OsStr, right: &OsStr) -> io::Result<bool> {
    use rustix::{
        fs::{fstatfs, ioctl_getflags, open, Mode, OFlags},
        io::Errno,
    };

    const FS_CASEFOLD_FL: u32 = 0x4000_0000;
    // Query the exact directory when possible. A missing flag is conclusive on ext4,
    // but other filesystems can implement insensitive lookup without this flag.
    let mode = (|| -> Result<_, Errno> {
        let dir = open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
        let flags = ioctl_getflags(&dir)?;
        Ok((
            flags.bits() & FS_CASEFOLD_FL != 0,
            fstatfs(&dir)?.f_type == 0xef53, // EXT4_SUPER_MAGIC
        ))
    })();
    match mode {
        Ok((true, _)) if both_ascii(left, right) => Ok(true),
        Ok((false, true)) => Ok(false),
        Ok(_)
        | Err(
            Errno::ACCESS
            | Errno::PERM
            | Errno::NOTTY
            | Errno::NOTSUP
            | Errno::INVAL
            | Errno::NOSYS,
        ) => compare_using_ann(path, left, right),
        Err(err) => Err(err.into()),
    }
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn directory_equates(path: &Path, left: &OsStr, right: &OsStr) -> io::Result<bool> {
    compare_using_ann(path, left, right)
}

#[cfg(not(any(windows, unix)))]
fn could_alias(_left: &OsStr, _right: &OsStr) -> io::Result<bool> {
    Ok(false)
}

#[cfg(not(any(windows, unix)))]
fn directory_equates(_path: &Path, _left: &OsStr, _right: &OsStr) -> io::Result<bool> {
    Ok(false)
}
