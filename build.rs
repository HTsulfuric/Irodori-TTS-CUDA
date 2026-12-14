// Compile the common kernels, plus only the SM86 variants in the bundled tables.
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn cuda(tool: &str, args: &[&str], input: &Path, output: &Path) {
    let exe = env::var_os("CUDA_HOME")
        .map(|p| PathBuf::from(p).join("bin").join(tool))
        .unwrap_or_else(|| tool.into());
    let mut cmd = Command::new(exe);
    if tool == "nvcc" {
        cmd.arg("-std=c++17");
        if let Some(dir) = env::var_os("CUDA_INCLUDE_DIR") {
            cmd.arg("-I").arg(dir);
        }
    }
    cmd.arg("--fmad=false")
        .args(args)
        .arg(input)
        .arg("-o")
        .arg(output);
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("{cmd:?}: {e}. Check CUDA_HOME and PATH."));
    assert!(status.success(), "{cmd:?} failed ({status})");
}

fn variant(src: &str, policy: usize) -> String {
    let mut src = src.to_owned();
    let cp = "cp.async.cg.shared.global ";
    let op = match policy {
        0 | 6..=8 => cp,
        1 | 5 => "cp.async.cg.shared.global.L2::128B ",
        2 => "cp.async.cg.shared.global.L2::256B ",
        3 => "cp.async.ca.shared.global ",
        4 => "cp.async.ca.shared.global.L2::128B ",
        9 => {
            src = src.replace(
                "cp.async.cg.shared.global [%0], [%1], 16, %2;",
                "cp.async.ca.shared.global [%0], [%1], 16, %2;",
            );
            cp
        }
        _ => panic!("unknown memory policy {policy}"),
    };
    let unroll = match policy {
        5 | 6 => 8,
        7 => 4,
        8 => 12,
        _ => 6,
    };
    src.replace(cp, op)
        .replace("#pragma unroll 6", &format!("#pragma unroll {unroll}"))
}

fn projection(out: &Path, stem: &str, table: &str, symbol: &str) {
    let mut groups = BTreeMap::<usize, BTreeSet<Vec<usize>>>::new();
    let base = Path::new("cuda/rtx3070");
    let src = fs::read_to_string(base.join(format!("{stem}.cu"))).unwrap();
    let data: Value =
        serde_json::from_slice(&fs::read(base.join(format!("{table}.json"))).unwrap()).unwrap();
    for row in data["rows"].as_array().unwrap() {
        let spec: Vec<usize> = if stem == "dense" {
            row[3]
                .as_str()
                .unwrap()
                .strip_prefix("proj_")
                .unwrap()
                .split('_')
                .map(|s| s.parse().unwrap())
                .collect()
        } else {
            serde_json::from_value(row[2].clone()).unwrap()
        };
        assert!((8..=9).contains(&spec.len()));
        groups
            .entry(spec.get(8).copied().unwrap_or(0))
            .or_default()
            .insert(spec);
    }
    let mut code = String::new();
    if stem == "glu" {
        code.push_str("extern \"C\" { __device__ unsigned short silu_bf16[65536]; }\n");
    }
    for (policy, specs) in groups {
        code.push_str(&format!(
            "namespace V{policy} {{\n{}\n",
            variant(&src, policy)
        ));
        for spec in specs {
            let s: Vec<_> = spec.iter().map(usize::to_string).collect();
            code.push_str(&format!(
                "ENTRY({symbol}_{},{})\n",
                s.join("_"),
                s[..8].join(",")
            ));
        }
        code.push_str("#undef ENTRY\n}\n");
    }
    let input = out.join(format!("{stem}.cu"));
    fs::write(&input, code).unwrap();
    cuda(
        "nvcc",
        &["--cubin", "-arch=sm_86"],
        &input,
        &out.join(format!("{stem}.cubin")),
    );
}

fn main() {
    for key in ["CUDA_HOME", "CUDA_INCLUDE_DIR"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    for path in ["cuda/common", "cuda/device/kernels.ptx", "cuda/rtx3070"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let rust_ptx = Path::new("cuda/device/kernels.ptx");
    let ptx = out.join("common.ptx");
    cuda(
        "nvcc",
        &["--ptx", "-arch=compute_80"],
        Path::new("cuda/common/kernels.cu"),
        &ptx,
    );
    cuda("ptxas", &["-arch=sm_80"], &ptx, &out.join("common80.cubin"));
    cuda(
        "ptxas",
        &["-arch=sm_80"],
        rust_ptx,
        &out.join("nvvm80.cubin"),
    );
    if env::var_os("CARGO_FEATURE_SM86").is_some() {
        cuda(
            "ptxas",
            &["-arch=sm_86"],
            rust_ptx,
            &out.join("nvvm86.cubin"),
        );
        cuda(
            "nvcc",
            &["--cubin", "-arch=sm_86"],
            Path::new("cuda/rtx3070/gate96.cu"),
            &out.join("gate96.cubin"),
        );
        projection(&out, "dense", "dispatch", "proj");
        projection(&out, "glu", "glu", "swiglu");
    }
}
