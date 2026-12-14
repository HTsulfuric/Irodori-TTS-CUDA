//! Pinned Hub snapshots. Only public model identifiers enter the downloader.
use anyhow::{Context, Result, ensure};
use hf_hub::{HFClient, HFClientSync, resolve_cache_dir};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{IsTerminal, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy)]
struct Repo {
    owner: &'static str,
    name: &'static str,
    revision: &'static str,
}

const MODEL: Repo = Repo {
    owner: "Aratako",
    name: "Irodori-TTS-v5-Small",
    revision: "4d96f8a7c51ae62c70b89ee34b735e521eb074c6",
};
const CODEC: Repo = Repo {
    owner: "Aratako",
    name: "Semantic-DACVAE-Japanese-32dim",
    revision: "47376ee24834d7a05a48ebabfe3cde29b3c5e214",
};
// Match the case-sensitive cache directory used by the upstream loader.
const MARK: Repo = Repo {
    owner: "sony",
    name: "silentcipher",
    revision: "a1c4d021905e0dc5b24be5f68db5fc4dba410ee1",
};

fn offline_env() -> bool {
    std::env::var("HF_HUB_OFFLINE").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

// All revisions are full commit hashes. Resolve only their exact snapshots.
// hf-hub 1.0 constructs a TLS client even for local_files_only. Keep offline
// operation independent of a system CA store, login state and the async runtime.
struct Hub {
    cache: PathBuf,
    offline: bool,
    client: Option<HFClientSync>,
}
impl Hub {
    fn new(offline: bool) -> Self {
        Self {
            cache: resolve_cache_dir(),
            offline: offline || offline_env(),
            client: None,
        }
    }
    fn cached(&self, asset: &Asset) -> Result<Option<PathBuf>> {
        let repo = asset.repo;
        let snapshot = |owner: &str, name: &str| {
            self.cache
                .join(format!("models--{owner}--{name}"))
                .join("snapshots")
                .join(repo.revision)
                .join(asset.name)
        };
        let path = snapshot(repo.owner, repo.name);
        if path.try_exists()? {
            return Ok(Some(path));
        }
        if repo.owner == MARK.owner {
            let alt = snapshot("Sony", "SilentCipher");
            if alt.try_exists()? {
                return Ok(Some(alt));
            }
        }
        Ok(None)
    }
    fn resolve(&mut self, asset: &Asset) -> Result<PathBuf> {
        if let Some(path) = self.cached(asset)? {
            return Ok(path);
        }
        ensure!(
            !self.offline,
            "missing in offline mode (checked the model directory and Hub cache)"
        );
        let client = match self.client.as_ref() {
            Some(c) => c,
            None => self.client.insert(
                HFClient::builder()
                    .endpoint("https://huggingface.co")
                    .cache_dir(&self.cache)
                    .build_sync()?,
            ),
        };
        let repo = asset.repo;
        if std::io::stderr().is_terminal() {
            eprintln!(
                "Downloading {}/{} at {} ({})",
                repo.owner, repo.name, repo.revision, asset.name
            );
        }
        client
            .model(repo.owner, repo.name)
            .download_file()
            .revision(repo.revision)
            .filename(asset.name)
            .send()
            .context("Hub download failed")
    }
}

pub(super) const TOKENIZER: &str = "tokenizer/tokenizer.json";

struct Asset {
    repo: Repo,
    name: &'static str,
    bytes: u64,
    digest: &'static str,
}
fn assets() -> impl Iterator<Item = Asset> {
    include_str!("../../tools/inputs.sha256")
        .lines()
        .map(|line| {
            let (digest, name) = line.split_once("  ").unwrap();
            let (repo, bytes) = match name {
                "model.safetensors" => (MODEL, 4_747_968_826),
                TOKENIZER => (MODEL, 6_721_090),
                "weights.pth" => (CODEC, 429_620_065),
                "44_1_khz/73999_iteration/enc_c.ckpt" => (MARK, 184_765),
                "44_1_khz/73999_iteration/dec_c.ckpt" => (MARK, 2_008_794),
                "44_1_khz/73999_iteration/hparams.yaml" => (MARK, 1474),
                _ => unreachable!("unknown input in compiled manifest"),
            };
            Asset {
                repo,
                name,
                bytes,
                digest,
            }
        })
}

// Same-directory publication without overwriting a file created by another process.
pub(super) struct Pending(pub PathBuf);
impl Pending {
    pub fn new(dst: &Path) -> Result<Self> {
        let nonce = getrandom::u64().map_err(|e| anyhow::anyhow!("random filename: {e}"))?;
        let path = dst.with_file_name(format!(".irodori-{nonce:016x}.part"));
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&path)?;
        Ok(Self(path))
    }
    pub fn publish(self, dst: &Path) -> Result<()> {
        fs::hard_link(&self.0, dst)
            .with_context(|| format!("cannot publish {} without overwriting", dst.display()))
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl Asset {
    fn verified(&self, path: &Path) -> Result<Mmap> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.len() == self.bytes,
            "unexpected size or file type"
        );
        // Local inputs and cache blobs must remain immutable while in use.
        let map = unsafe { Mmap::map(&file)? };
        ensure!(
            format!("{:x}", Sha256::digest(&map)) == self.digest,
            "input SHA-256 mismatch"
        );
        Ok(map)
    }
    fn install(&self, source: &Path, path: &Path) -> Result<Mmap> {
        // A Hub snapshot normally points at a blob via a relative symlink.
        // Link the verified blob itself so pruning the cache cannot break DIR.
        let blob = source.canonicalize()?;
        let map = self
            .verified(&blob)
            .with_context(|| format!("invalid Hub cache entry {}", source.display()))?;
        fs::create_dir_all(path.parent().unwrap())?;
        match fs::hard_link(&blob, path) {
            Ok(()) => Ok(map),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::CrossesDevices
                        | std::io::ErrorKind::PermissionDenied
                        | std::io::ErrorKind::Unsupported
                ) =>
            {
                let tmp = Pending::new(path)?;
                let mut out = File::options().write(true).open(&tmp.0)?;
                out.write_all(&map)?;
                out.sync_all()?;
                tmp.publish(path)?;
                Ok(map)
            }
            Err(e) => Err(e.into()),
        }
    }
    fn open(&self, dir: &Path, hub: &mut Hub) -> Result<Mmap> {
        let path = dir.join(self.name);
        if path.try_exists()? {
            return self.verified(&path);
        }
        self.install(&hub.resolve(self)?, &path)
    }
}

// A cold offline miss must not leave a new, empty model directory behind.
pub(super) fn preflight(dir: &Path, offline: bool) -> Result<()> {
    if (offline || offline_env()) && !dir.try_exists()? {
        let mut hub = Hub::new(true);
        for asset in assets() {
            hub.resolve(&asset)
                .with_context(|| format!("finding {}", asset.name))?;
        }
    }
    Ok(())
}

pub(super) type Inputs = std::collections::HashMap<&'static str, Mmap>;
pub(super) fn open(dir: &Path, offline: bool, tokenizer_only: bool) -> Result<Inputs> {
    let mut hub = Hub::new(offline);
    assets()
        .filter(|a| !tokenizer_only || a.name == TOKENIZER)
        .map(|a| {
            let bytes = a
                .open(dir, &mut hub)
                .with_context(|| format!("preparing {}", dir.join(a.name).display()))?;
            Ok((a.name, bytes))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pending_files_never_clobber_the_destination() {
        let root = std::env::temp_dir().join(format!("irodori-{:016x}", getrandom::u64().unwrap()));
        fs::create_dir(&root).unwrap();
        let dst = root.join("asset");
        let pending = Pending::new(&dst).unwrap();
        let tmp = pending.0.clone();
        fs::write(&tmp, b"new").unwrap();
        fs::write(&dst, b"old").unwrap();
        assert!(pending.publish(&dst).is_err());
        assert_eq!(fs::read(&dst).unwrap(), b"old");
        assert!(!tmp.exists());
        fs::remove_dir_all(root).unwrap();
    }
    fn tiny(repo: Repo) -> Asset {
        Asset {
            repo,
            name: "test",
            bytes: 3,
            digest: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        }
    }

    #[test]
    fn only_a_verified_blob_can_enter_the_model_dir() {
        use std::os::unix::fs::{MetadataExt, symlink};
        let root = std::env::temp_dir().join(format!("irodori-{:016x}", getrandom::u64().unwrap()));
        let mut hub = Hub {
            cache: root.join("hub"),
            offline: true,
            client: None,
        };
        let asset = tiny(MODEL);
        let dir = root.join("models");
        let repo = hub.cache.join("models--Aratako--Irodori-TTS-v5-Small");
        let rev = repo.join("snapshots").join(MODEL.revision);
        fs::create_dir_all(&rev).unwrap();
        fs::write(repo.join("snapshots/test"), b"abc").unwrap();
        assert!(asset.open(&dir, &mut hub).is_err());
        let blob = repo.join("blob");
        symlink("../../blob", rev.join("test")).unwrap();
        for data in [&b"ab"[..], b"abcd", b"bad"] {
            fs::write(&blob, data).unwrap();
            assert!(asset.open(&dir, &mut hub).is_err());
            assert!(!dir.join("test").exists());
        }
        fs::write(&blob, b"abc").unwrap();
        let map = asset.open(&dir, &mut hub).unwrap();
        assert_eq!(&map[..], b"abc");
        assert_eq!(
            fs::metadata(dir.join("test")).unwrap().ino(),
            fs::metadata(&blob).unwrap().ino()
        );
        fs::remove_dir_all(&hub.cache).unwrap();
        assert_eq!(&asset.open(&dir, &mut hub).unwrap()[..], b"abc");
        assert!(hub.client.is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn both_silentcipher_snapshot_spellings_work_offline() {
        let root = std::env::temp_dir().join(format!("irodori-{:016x}", getrandom::u64().unwrap()));
        let mut hub = Hub {
            cache: root.clone(),
            offline: true,
            client: None,
        };
        for repo in ["models--Sony--SilentCipher", "models--sony--silentcipher"] {
            let dir = root.join(repo).join("snapshots").join(MARK.revision);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("test"), b"abc").unwrap();
            assert_eq!(hub.resolve(&tiny(MARK)).unwrap(), dir.join("test"));
        }
        assert!(hub.client.is_none());
        assert_eq!(assets().count(), 6);
        fs::remove_dir_all(root).unwrap();
    }
}
