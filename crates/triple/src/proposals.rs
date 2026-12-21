use std::fmt::{self, Display, Formatter};

use crate::InvalidTriple;

/// Pinned SHA-256 digest of the vendored `data/evm-proposals.toml` table.
pub const EVM_PROPOSALS_TOML_SHA256: &str =
    "07181530b12b275e7620e695d70dbdfb693dd0620186c38cdd00fd17f9111279";

/// Exact contents of the vendored `data/evm-proposals.toml` table.
pub const EVM_PROPOSALS_TOML: &str = include_str!("../data/evm-proposals.toml");

#[derive(Debug, Clone, Copy)]
struct ComboSpec {
    canonical: &'static str,
    aliases: &'static [&'static str],
    legacy: bool,
    enabled_ids: &'static [u16],
    revisions: &'static [&'static str],
    runnable_runtime: bool,
    runnable_fevm_cli: bool,
    has_variable_claims: bool,
    has_txparam_sig_hash: bool,
    set_self_delegate_in_initcode: bool,
    selfdestruct_reverts_in_frame_tx: bool,
}

const COMBO_SPECS: [ComboSpec; 25] = [
    // Base forks (no frame transaction proposals).
    ComboSpec {
        canonical: "osaka",
        aliases: &[],
        legacy: false,
        enabled_ids: &[],
        revisions: &[],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: false,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "amsterdam",
        aliases: &[],
        legacy: false,
        enabled_ids: &[],
        revisions: &[],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: false,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    // New master targets (legacy = false).
    ComboSpec {
        canonical: "bogota@70b153fe",
        aliases: &["bogota@latest"],
        legacy: false,
        enabled_ids: &[7851, 8141, 8151, 8483, 8565],
        revisions: &[
            "eip-7851@70b153fe",
            "eip-8141@70b153fe",
            "eip-8151@70b153fe",
            "eip-8483@70b153fe",
            "eip-8565@70b153fe",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: false,
        has_variable_claims: true,
        has_txparam_sig_hash: false,
        set_self_delegate_in_initcode: true,
        selfdestruct_reverts_in_frame_tx: true,
    },
    ComboSpec {
        canonical: "bogota@70b153fe+12932",
        aliases: &[],
        legacy: false,
        enabled_ids: &[7851, 8141, 8151, 8483, 8565, 12932],
        revisions: &[
            "eip-7851@70b153fe",
            "eip-8141@70b153fe",
            "eip-8151@70b153fe",
            "eip-8483@70b153fe",
            "eip-8565@70b153fe",
            "pr-12932@4cebdca7",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: false,
        has_variable_claims: true,
        has_txparam_sig_hash: false,
        set_self_delegate_in_initcode: true,
        selfdestruct_reverts_in_frame_tx: true,
    },
    ComboSpec {
        canonical: "bogota@70b153fe+12907",
        aliases: &[],
        legacy: false,
        enabled_ids: &[7851, 8141, 8151, 8483, 8565, 12907],
        revisions: &[
            "eip-7851@70b153fe",
            "eip-8141@70b153fe",
            "eip-8151@70b153fe",
            "eip-8483@70b153fe",
            "eip-8565@70b153fe",
            "pr-12907@81110233",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: false,
        has_variable_claims: true,
        has_txparam_sig_hash: false,
        set_self_delegate_in_initcode: true,
        selfdestruct_reverts_in_frame_tx: true,
    },
    ComboSpec {
        canonical: "bogota@c3fefb29",
        aliases: &[],
        legacy: false,
        enabled_ids: &[7851, 8141, 8151, 8483, 12845],
        revisions: &[
            "eip-7851@c3fefb29",
            "eip-8141@c3fefb29",
            "eip-8151@c3fefb29",
            "eip-8483@c3fefb29",
            "pr-12845@c3fefb29",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: false,
        has_variable_claims: true,
        has_txparam_sig_hash: false,
        set_self_delegate_in_initcode: true,
        selfdestruct_reverts_in_frame_tx: true,
    },
    // Legacy frozen targets: fevm BUILT_PINS (10 pins).
    ComboSpec {
        canonical: "bogota",
        aliases: &["hegota-devnet-0", "bogota+8141"],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@4ac9c0fd",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota-7851+8298",
        aliases: &["bogota+8298-7851", "bogota-eip8298"],
        legacy: true,
        enabled_ids: &[8141, 8151, 8298, 8483],
        revisions: &[
            "eip-8141@4ac9c0fd",
            "eip-8151@78597b80",
            "eip-8298@43032fdb",
            "eip-8483@05c188b0",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+4758+7906+8250+8253+8272",
        aliases: &["bogota-provisional", "bogota+8253+8272+7906+4758+8250"],
        legacy: true,
        enabled_ids: &[4758, 7851, 7906, 8141, 8151, 8250, 8253, 8272, 8483],
        revisions: &[
            "eip-4758@3dd83967",
            "eip-7851@3e077bf4",
            "eip-7906@7188434f",
            "eip-8141@4ac9c0fd",
            "eip-8151@78597b80",
            "eip-8250@247fb3ff",
            "eip-8253@0cc66cb8",
            "eip-8272@5e32ce9a",
            "eip-8483@05c188b0",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+12930",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483, 12930],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
            "pr-12930@f052d78b",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: true,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+12907",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483, 12907],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@4ac9c0fd",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
            "pr-12907@81110233",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+12907+12930",
        aliases: &["bogota+12930+12907"],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483, 12907, 12930],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
            "pr-12907@81110233",
            "pr-12930@f052d78b",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: true,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+12930+12931+12932",
        aliases: &[
            "bogota+12932+12930+12931",
            "bogota+12930+12932+12931",
            "bogota+12931+12932+12930",
        ],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483, 12930, 12931, 12932],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
            "pr-12930@f052d78b",
            "pr-12931@3930777c",
            "pr-12932@ee55b436",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: true,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+12845",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483, 12845],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
            "pr-12845@03f379c3",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+8250+12845",
        aliases: &["bogota+12845+8250"],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8250, 8483, 12845],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8250@247fb3ff",
            "eip-8483@05c188b0",
            "pr-12845@03f379c3",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+8250+12930+12931+12932",
        aliases: &["bogota+12930+12931+12932+8250"],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8250, 8483, 12930, 12931, 12932],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8250@247fb3ff",
            "eip-8483@05c188b0",
            "pr-12930@f052d78b",
            "pr-12931@3930777c",
            "pr-12932@ee55b436",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: true,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    // Legacy frozen targets: fevm alias-only pins.
    ComboSpec {
        canonical: "hegota-v0.1.0",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
        ],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota-frames",
        aliases: &[],
        legacy: true,
        enabled_ids: &[8141],
        revisions: &["eip-8141@2a8d5a46"],
        runnable_runtime: true,
        runnable_fevm_cli: true,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    // Legacy compiler-only combos (not built pins in fevm CLI).
    ComboSpec {
        canonical: "bogota+7906",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 7906, 8141, 8151, 8483],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-7906@7188434f",
            "eip-8141@4ac9c0fd",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
        ],
        runnable_runtime: false,
        runnable_fevm_cli: false,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+8250",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8250, 8483],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@4ac9c0fd",
            "eip-8151@78597b80",
            "eip-8250@247fb3ff",
            "eip-8483@05c188b0",
        ],
        runnable_runtime: false,
        runnable_fevm_cli: false,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota-7851",
        aliases: &[],
        legacy: true,
        enabled_ids: &[8141, 8151, 8483],
        revisions: &["eip-8141@4ac9c0fd", "eip-8151@78597b80", "eip-8483@05c188b0"],
        runnable_runtime: false,
        runnable_fevm_cli: false,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota-8151",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8483],
        revisions: &["eip-7851@3e077bf4", "eip-8141@4ac9c0fd", "eip-8483@05c188b0"],
        runnable_runtime: false,
        runnable_fevm_cli: false,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota-8483",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151],
        revisions: &["eip-7851@3e077bf4", "eip-8141@4ac9c0fd", "eip-8151@78597b80"],
        runnable_runtime: false,
        runnable_fevm_cli: false,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+7906+12930",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 7906, 8141, 8151, 8483, 12930],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-7906@7188434f",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
            "pr-12930@f052d78b",
        ],
        runnable_runtime: false,
        runnable_fevm_cli: false,
        has_variable_claims: true,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
    ComboSpec {
        canonical: "bogota+12907+12845",
        aliases: &[],
        legacy: true,
        enabled_ids: &[7851, 8141, 8151, 8483, 12845, 12907],
        revisions: &[
            "eip-7851@3e077bf4",
            "eip-8141@2a8d5a46",
            "eip-8151@78597b80",
            "eip-8483@05c188b0",
            "pr-12845@03f379c3",
            "pr-12907@81110233",
        ],
        runnable_runtime: false,
        runnable_fevm_cli: false,
        has_variable_claims: false,
        has_txparam_sig_hash: true,
        set_self_delegate_in_initcode: false,
        selfdestruct_reverts_in_frame_tx: false,
    },
];

/// A resolved entry from the explicit proposal combination table
/// (`data/evm-proposals.toml`). Equality compares resolved combo identity, never
/// raw input spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProposalCombo(u8);

impl ProposalCombo {
    pub const OSAKA: Self = Self(0);
    pub const AMSTERDAM: Self = Self(1);
    pub const BOGOTA_70B153FE: Self = Self(2);
    pub const BOGOTA_70B153FE_12932: Self = Self(3);
    pub const BOGOTA_70B153FE_12907: Self = Self(4);
    pub const BOGOTA_C3FEFB29: Self = Self(5);
    pub const DEVNET0: Self = Self(6);

    pub const fn table_sha256() -> &'static str {
        EVM_PROPOSALS_TOML_SHA256
    }

    pub fn all() -> impl Iterator<Item = Self> {
        (0..COMBO_SPECS.len() as u8).map(Self)
    }

    fn spec(self) -> &'static ComboSpec {
        &COMBO_SPECS[self.0 as usize]
    }

    pub fn canonical(self) -> &'static str {
        self.spec().canonical
    }

    pub fn aliases(self) -> &'static [&'static str] {
        self.spec().aliases
    }

    pub fn is_legacy(self) -> bool {
        self.spec().legacy
    }

    pub fn runnable_runtime(self) -> bool {
        self.spec().runnable_runtime
    }

    pub fn runnable_fevm_cli(self) -> bool {
        self.spec().runnable_fevm_cli
    }

    /// Enabled EIP/PR numbers in ascending numeric order.
    pub fn enabled_ids(self) -> &'static [u16] {
        self.spec().enabled_ids
    }

    /// Exact revision ids from `evm-proposals.toml`.
    pub fn revisions(self) -> &'static [&'static str] {
        self.spec().revisions
    }

    pub fn has(self, number: u16) -> bool {
        self.enabled_ids().binary_search(&number).is_ok()
    }

    /// Whether `HASCLAIM(verifier, offset, length)` (memory form) is active.
    pub fn has_variable_claims(self) -> bool {
        self.spec().has_variable_claims
    }

    /// Whether EIP-8565 `VOUCH` (`0xa5`) is active.
    pub fn has_vouch(self) -> bool {
        self.has(8565)
    }

    /// Whether `TXPARAM(0x08)` (`TXPARAM_SIG_HASH`) is present in this target revision.
    pub fn has_txparam_sig_hash(self) -> bool {
        self.spec().has_txparam_sig_hash
    }

    pub fn allows_approve(self) -> bool {
        self.has(8141)
    }

    pub fn allows_frame_ops(self) -> bool {
        self.has(8141)
    }

    pub fn allows_set_self_delegate(self) -> bool {
        self.has(7851)
    }

    pub fn allows_set_self_delegate_in_initcode(self) -> bool {
        self.spec().set_self_delegate_in_initcode
    }

    pub fn allows_set_code_from(self) -> bool {
        self.has(8298)
    }

    pub fn allows_tx_trace(self) -> bool {
        self.has(7906)
    }

    pub fn allows_event_data_copy(self) -> bool {
        self.has(7906)
    }

    pub fn has_keyed_nonces(self) -> bool {
        self.has(8250)
    }

    pub fn selfdestruct_reverts_in_frame_tx(self) -> bool {
        self.spec().selfdestruct_reverts_in_frame_tx
    }

    /// Whether `proposal` (as returned by `evm_proposal` in `sonatina-ir`) is
    /// satisfied by this combination. Variable-claim `HASCLAIM` (12930) is
    /// satisfied both by legacy `+12930` combos and by master revisions that
    /// folded PR #12930 into EIP-8141.
    pub fn supports_proposal(self, proposal: u16) -> bool {
        if proposal == 12930 {
            self.has_variable_claims()
        } else {
            self.has(proposal)
        }
    }

    /// Parse a target combo string (canonical name or explicit alias) against
    /// the vendored `evm-proposals.toml` table.
    pub fn parse(s: &str) -> Result<Self, InvalidTriple> {
        if s.bytes().any(|b| b.is_ascii_uppercase()) {
            return Err(InvalidTriple::InvalidProposal(format!(
                "case_mismatch: `{s}` must be lowercase"
            )));
        }
        for (idx, spec) in COMBO_SPECS.iter().enumerate() {
            if s == spec.canonical || spec.aliases.contains(&s) {
                return Ok(Self(idx as u8));
            }
        }
        Err(classify_rejection(s))
    }
}

impl Display for ProposalCombo {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.canonical())
    }
}

fn has_leading_zero_number(s: &str) -> bool {
    let mut rest = s;
    while let Some(pos) = rest.find(['+', '-']) {
        let after = &rest[pos + 1..];
        let end = after.find(['+', '-']).unwrap_or(after.len());
        let token = &after[..end];
        if token.len() > 1
            && token.starts_with('0')
            && token.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
        rest = &after[end..];
    }
    false
}

fn classify_rejection(s: &str) -> InvalidTriple {
    let msg = if has_leading_zero_number(s) {
        format!("leading_zero: proposal numbers in `{s}` must not have leading zeros")
    } else if s == "bogota@70b153fe+12930" || s == "bogota@70b153fe+12931" {
        format!(
            "merged_pr_on_master: `{s}` is already merged into EIP-8141 at commit 17e50434e1fa956e166e6904da52d7d704b8ed87"
        )
    } else if s.starts_with("bogota-8141+") {
        format!("legacy_missing_8141: `{s}` disables EIP-8141 while enabling a dependent proposal")
    } else if s == "bogota+7851+8298" || s == "bogota+8298" {
        format!("conflicting_opcodes: `{s}` enables both EIP-7851 and EIP-8298 on opcode 0xa7")
    } else if s.starts_with("bogota@70b153fe")
        || s.starts_with("bogota@latest")
        || s.starts_with("bogota@c3fefb29")
        || s.starts_with("osaka+")
        || s.starts_with("osaka-")
        || s.starts_with("amsterdam+")
        || s.starts_with("amsterdam-")
    {
        format!("not_in_table: `{s}` is not an explicit entry in evm-proposals.toml")
    } else if let Some(rest) = s.strip_prefix("bogota")
        && (rest.starts_with('+') || rest.starts_with('-'))
    {
        let mut numeric = true;
        let mut rem = rest;
        while !rem.is_empty() {
            let after = &rem[1..];
            let end = after.find(['+', '-']).unwrap_or(after.len());
            let token = &after[..end];
            if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
                numeric = false;
                break;
            }
            rem = &after[end..];
        }
        if numeric {
            format!("not_in_table: `{s}` is not an explicit entry in evm-proposals.toml")
        } else {
            format!("unknown_combo: `{s}` is not a recognized target combo")
        }
    } else {
        format!("unknown_combo: `{s}` is not a recognized target combo")
    };
    InvalidTriple::InvalidProposal(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTORS_TOML: &str = include_str!("../data/evm-proposals-vectors.toml");

    // Minimal FIPS 180-4 SHA-256 implementation so `sonatina-triple` needs no
    // new dependencies just to verify the vendored table digest.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut msg = data.to_vec();
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, word) in chunk.chunks_exact(4).enumerate() {
                w[i] = u32::from_be_bytes(word.try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }
            for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *dst = dst.wrapping_add(add);
            }
        }
        let mut out = String::with_capacity(64);
        for word in h {
            for byte in word.to_be_bytes() {
                out.push_str(&format!("{byte:02x}"));
            }
        }
        out
    }

    fn parse_toml_sections(toml: &str, header: &str) -> Vec<Vec<(String, String)>> {
        let mut sections = Vec::new();
        let mut current: Option<Vec<(String, String)>> = None;
        let mut lines = toml.lines().peekable();
        while let Some(raw) = lines.next() {
            let line = raw.trim();
            if line == header {
                if let Some(sec) = current.take() {
                    sections.push(sec);
                }
                current = Some(Vec::new());
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                if let Some(sec) = current.take() {
                    sections.push(sec);
                }
                continue;
            }
            let Some(sec) = current.as_mut() else {
                continue;
            };
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val_start)) = line.split_once('=') else {
                continue;
            };
            let mut val = val_start.trim().to_string();
            if val.starts_with('[') && !val.contains(']') {
                for next in lines.by_ref() {
                    let trimmed = next.trim();
                    val.push(' ');
                    val.push_str(trimmed);
                    if trimmed.contains(']') {
                        break;
                    }
                }
            }
            sec.push((key.trim().to_string(), val));
        }
        if let Some(sec) = current.take() {
            sections.push(sec);
        }
        sections
    }

    fn unquote(val: &str) -> &str {
        val.strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or_else(|| panic!("expected quoted string, got `{val}`"))
    }

    fn parse_string_array(val: &str) -> Vec<String> {
        let inner = val
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or_else(|| panic!("expected array, got `{val}`"))
            .trim();
        if inner.is_empty() {
            return Vec::new();
        }
        inner
            .split(',')
            .map(|item| unquote(item.trim()).to_string())
            .collect()
    }

    fn parse_u16_array(val: &str) -> Vec<u16> {
        let inner = val
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or_else(|| panic!("expected array, got `{val}`"))
            .trim();
        if inner.is_empty() {
            return Vec::new();
        }
        inner
            .split(',')
            .map(|item| item.trim().parse::<u16>().unwrap())
            .collect()
    }

    fn field<'a>(sec: &'a [(String, String)], name: &str) -> &'a str {
        sec.iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
            .unwrap_or_else(|| panic!("missing field `{name}` in {sec:?}"))
    }

    #[test]
    fn vendored_proposals_toml_sha256_matches_pin() {
        assert_eq!(sha256_hex(EVM_PROPOSALS_TOML.as_bytes()), EVM_PROPOSALS_TOML_SHA256);
    }

    #[test]
    fn combo_table_matches_vendored_toml_exactly() {
        let sections = parse_toml_sections(EVM_PROPOSALS_TOML, "[[combos]]");
        assert_eq!(sections.len(), COMBO_SPECS.len(), "combo count mismatch");
        for (idx, (sec, spec)) in sections.iter().zip(COMBO_SPECS.iter()).enumerate() {
            assert_eq!(unquote(field(sec, "canonical")), spec.canonical, "combo {idx}");
            assert_eq!(
                parse_string_array(field(sec, "aliases")),
                spec.aliases.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                "combo {idx} aliases"
            );
            assert_eq!(
                field(sec, "legacy").parse::<bool>().unwrap(),
                spec.legacy,
                "combo {idx} legacy"
            );
            assert_eq!(
                parse_u16_array(field(sec, "enabled_ids")),
                spec.enabled_ids,
                "combo {idx} enabled_ids"
            );
            assert_eq!(
                parse_string_array(field(sec, "revisions")),
                spec.revisions.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                "combo {idx} revisions"
            );
            assert_eq!(
                field(sec, "runnable_runtime").parse::<bool>().unwrap(),
                spec.runnable_runtime,
                "combo {idx} runnable_runtime"
            );
            assert_eq!(
                field(sec, "runnable_fevm_cli").parse::<bool>().unwrap(),
                spec.runnable_fevm_cli,
                "combo {idx} runnable_fevm_cli"
            );
        }
    }

    #[test]
    fn conformance_vectors_all_pass() {
        let vectors = parse_toml_sections(VECTORS_TOML, "[[vectors]]");
        assert_eq!(vectors.len(), 53, "expected 53 conformance vectors");
        for vec in &vectors {
            let input = unquote(field(vec, "input"));
            let expect = unquote(field(vec, "expect"));
            match expect {
                "accept" => {
                    let canonical = unquote(field(vec, "canonical"));
                    let legacy = field(vec, "legacy").parse::<bool>().unwrap();
                    let enabled_ids = parse_u16_array(field(vec, "enabled_ids"));
                    let runnable_runtime = field(vec, "runnable_runtime").parse::<bool>().unwrap();
                    let combo = ProposalCombo::parse(input)
                        .unwrap_or_else(|e| panic!("vector `{input}` should accept, got {e}"));
                    assert_eq!(combo.canonical(), canonical, "canonical for `{input}`");
                    assert_eq!(combo.is_legacy(), legacy, "legacy for `{input}`");
                    assert_eq!(combo.enabled_ids(), enabled_ids.as_slice(), "enabled_ids for `{input}`");
                    assert_eq!(combo.runnable_runtime(), runnable_runtime, "runnable_runtime for `{input}`");

                    let triple = crate::TargetTriple::parse(&format!("evm-ethereum-{input}"))
                        .unwrap_or_else(|e| panic!("triple `evm-ethereum-{input}` should accept, got {e}"));
                    assert_eq!(triple.to_string(), format!("evm-ethereum-{canonical}"));
                    assert_eq!(triple.operating_system.proposal_combo(), Some(combo));
                }
                "reject" => {
                    let reason = unquote(field(vec, "reason"));
                    let err = ProposalCombo::parse(input)
                        .expect_err(&format!("vector `{input}` should reject ({reason})"));
                    assert!(
                        err.to_string().contains(reason),
                        "vector `{input}`: expected reason `{reason}` in `{err}`"
                    );
                    assert!(
                        crate::TargetTriple::parse(&format!("evm-ethereum-{input}")).is_err(),
                        "triple `evm-ethereum-{input}` should reject"
                    );
                }
                other => panic!("unexpected expect value `{other}` for `{input}`"),
            }
        }
    }

    #[test]
    fn master_and_legacy_feature_flags() {
        let master = ProposalCombo::parse("bogota@70b153fe").unwrap();
        assert_eq!(ProposalCombo::parse("bogota@latest").unwrap(), master);
        assert!(!master.is_legacy());
        assert!(master.has_variable_claims());
        assert!(master.has_vouch());
        assert!(!master.has_txparam_sig_hash());
        assert!(master.allows_set_self_delegate_in_initcode());
        assert!(master.selfdestruct_reverts_in_frame_tx());
        assert!(master.supports_proposal(12930));
        assert!(master.supports_proposal(8565));

        let pr12845 = ProposalCombo::parse("bogota@c3fefb29").unwrap();
        assert!(!pr12845.is_legacy());
        assert!(pr12845.has_variable_claims());
        assert!(!pr12845.has_vouch());
        assert!(!pr12845.has_txparam_sig_hash());
        assert!(pr12845.allows_set_self_delegate_in_initcode());
        assert!(pr12845.selfdestruct_reverts_in_frame_tx());
        assert!(pr12845.supports_proposal(12930));
        assert!(!pr12845.supports_proposal(8565));

        let devnet0 = ProposalCombo::parse("bogota").unwrap();
        assert_eq!(ProposalCombo::parse("hegota-devnet-0").unwrap(), devnet0);
        assert_eq!(ProposalCombo::parse("bogota+8141").unwrap(), devnet0);
        assert!(devnet0.is_legacy());
        assert!(!devnet0.has_variable_claims());
        assert!(!devnet0.has_vouch());
        assert!(devnet0.has_txparam_sig_hash());
        assert!(!devnet0.allows_set_self_delegate_in_initcode());
        assert!(!devnet0.selfdestruct_reverts_in_frame_tx());

        let pq40 = ProposalCombo::parse("bogota+12930+12931+12932").unwrap();
        assert!(pq40.is_legacy());
        assert!(pq40.has_variable_claims());
        assert!(!pq40.has_vouch());
        assert!(pq40.has_txparam_sig_hash());
    }
}
