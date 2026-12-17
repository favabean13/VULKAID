// The entries of `by_hash::OPT_PASSES`: data only, read by the code there (which says what an
// entry means); not part of the translator's identity (`crate::sources`): each program's cache
// key takes what applies to it (`crate::emit::rules_for`).
//
// A program's clean-up passes (`emit::shader_opt`, the bits of `bitcode::opt`) held to the
// entry's bits, with `LARP_SHADER_OPT` on top: for telling a translator fault from a clean-up
// fault in one program without translating every other again. 0: none.
&[
    // (none: an unreviewed entry for the deferred lighting pass that held its clean-up
    // passes to none was taken out; it cost a full-screen pass its optimisation)
]
