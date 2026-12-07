"""Stage 00: enumerate candidate mechanisms for a reaction.

This is a lookup table, not inference, and it is honest about that. A balanced
equation does not name a mechanism -- ester hydrolysis alone has four -- and
nothing in a SMILES string tells you which path the chemistry takes. So the
table holds the known alternatives per reaction class and the pipeline carries
all of them forward in parallel.

With RDKit installed, `classify` guesses the class from an atom-mapped
reaction SMILES. Without it, pass the class explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Mechanism, Step

try:  # pragma: no cover - exercised only where RDKit is installed
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import AllChem  # type: ignore

    HAVE_RDKIT = True
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore
    AllChem = None  # type: ignore
    HAVE_RDKIT = False


class UnknownReactionClass(LookupError):
    """No mechanism set is known for this reaction class."""


@dataclass(frozen=True)
class Reaction:
    """An atom-mapped reaction. The mapping is what fixes which bonds break."""

    smiles: str
    reaction_class: str | None = None

    def __post_init__(self) -> None:
        if ">>" not in self.smiles:
            raise ValueError(
                f"{self.smiles!r} is not a reaction SMILES (expected 'reactants>>products')"
            )

    @property
    def reactants(self) -> str:
        return self.smiles.split(">>", 1)[0]

    @property
    def products(self) -> str:
        return self.smiles.split(">>", 1)[1]

    @property
    def is_atom_mapped(self) -> bool:
        return ":" in self.reactants and "]" in self.reactants


# Each entry is the set of mechanisms that a textbook would make you choose
# between. The point of enumerating them is that you cannot choose correctly
# without the answer you are trying to compute.
MECHANISM_TABLE: dict[str, list[Mechanism]] = {
    "ester_hydrolysis": [
        Mechanism(
            id="BAc2",
            name="Base-catalysed, acyl-oxygen, bimolecular",
            steps=[
                Step(
                    "hydroxide addition to carbonyl",
                    forming=[("O_nuc", "C_carbonyl")],
                    charge_develops="negative on carbonyl oxygen",
                ),
                Step(
                    "collapse, alkoxide leaves",
                    breaking=[("C_carbonyl", "O_alkyl")],
                    charge_develops="negative on leaving alkoxide",
                ),
            ],
            rate_determining_index=0,
            notes="Tetrahedral intermediate. Needs an oxyanion hole; do not "
            "over-stabilise the intermediate or turnover dies.",
        ),
        Mechanism(
            id="AAc2",
            name="Acid-catalysed, acyl-oxygen, bimolecular",
            steps=[
                Step("carbonyl protonation", charge_develops="positive on carbonyl"),
                Step(
                    "water addition",
                    forming=[("O_water", "C_carbonyl")],
                    charge_develops="positive on attacking water",
                ),
                Step("collapse, alcohol leaves", breaking=[("C_carbonyl", "O_alkyl")]),
            ],
            rate_determining_index=1,
            notes="General acid needed with a pKa matched to the carbonyl.",
        ),
        Mechanism(
            id="AAl1",
            name="Acid-catalysed, alkyl-oxygen, unimolecular",
            steps=[
                Step("alkyl oxygen protonation"),
                Step(
                    "ionisation to carbocation",
                    breaking=[("C_alkyl", "O_alkyl")],
                    charge_develops="positive on alkyl carbon",
                ),
                Step("water capture", forming=[("O_water", "C_alkyl")]),
            ],
            rate_determining_index=1,
            notes="Only for stabilised carbocations (tertiary, benzylic). "
            "Needs an anionic or pi-rich pocket, not an oxyanion hole.",
        ),
        Mechanism(
            id="BAl1",
            name="Base conditions, alkyl-oxygen, unimolecular",
            steps=[
                Step(
                    "ionisation",
                    breaking=[("C_alkyl", "O_alkyl")],
                    charge_develops="positive on alkyl carbon",
                ),
                Step("capture", forming=[("O_nuc", "C_alkyl")]),
            ],
            rate_determining_index=0,
            notes="Rare. Included because excluding it is a decision, not a default.",
        ),
    ],
    "amide_hydrolysis": [
        Mechanism(
            id="BAc2-amide",
            name="Base-catalysed acyl substitution",
            steps=[
                Step(
                    "nucleophile addition",
                    forming=[("O_nuc", "C_carbonyl")],
                    charge_develops="negative on carbonyl oxygen",
                ),
                Step("collapse, amine leaves", breaking=[("C_carbonyl", "N_amide")]),
            ],
            rate_determining_index=1,
            notes="Amine is a poor leaving group; collapse is usually rate "
            "determining and needs general acid assistance.",
        ),
        Mechanism(
            id="covalent-triad",
            name="Covalent catalysis via a nucleophile-His-acid triad",
            steps=[
                Step("acylation", forming=[("Nuc_enzyme", "C_carbonyl")]),
                Step("amine release", breaking=[("C_carbonyl", "N_amide")]),
                Step("deacylation by water", breaking=[("Nuc_enzyme", "C_carbonyl")]),
            ],
            rate_determining_index=0,
            notes="Two tetrahedral intermediates and an acyl-enzyme. The "
            "acyl-enzyme must be resolved, not merely formed.",
        ),
    ],
    "retroaldol": [
        Mechanism(
            id="enamine",
            name="Lysine enamine (Class I aldolase)",
            steps=[
                Step("carbinolamine formation", forming=[("NZ_lys", "C_carbonyl")]),
                Step("dehydration to iminium", breaking=[("C_carbonyl", "O_carbonyl")]),
                Step(
                    "retro-aldol C-C cleavage",
                    breaking=[("C_alpha", "C_beta")],
                    charge_develops="negative delocalised into enamine",
                ),
            ],
            rate_determining_index=2,
            notes="Needs a lysine with a depressed pKa and a hydrogen-bonding "
            "network to position it. The evolved tetrad is Lys/Tyr/Tyr/Asn.",
        ),
        Mechanism(
            id="metal-enolate",
            name="Divalent metal enolate (Class II aldolase)",
            steps=[
                Step(
                    "metal-stabilised enolate formation",
                    breaking=[("C_alpha", "C_beta")],
                    charge_develops="negative on enolate oxygen",
                )
            ],
            rate_determining_index=0,
            notes="Concerted on the C-C coordinate; the metal does the work "
            "an oxyanion hole does elsewhere.",
        ),
    ],
    "metallohydrolase": [
        Mechanism(
            id="zn-hydroxide",
            name="Metal-activated hydroxide attack",
            steps=[
                Step(
                    "hydroxide attack on carbonyl",
                    forming=[("O_hydroxide", "C_carbonyl")],
                    charge_develops="negative on carbonyl oxygen, metal-stabilised",
                ),
                Step("collapse, leaving group departs", breaking=[("C_carbonyl", "O_leaving")]),
            ],
            rate_determining_index=0,
            notes="The metal is both Lewis acid and nucleophile source. A "
            "general base that activates the water is worth adding: in the "
            "published campaign it doubled the hit rate and tripled k_cat/K_M.",
        ),
    ],
}


_CLASS_PATTERNS: list[tuple[str, str, str]] = [
    # (reaction_class, reactant SMARTS, product SMARTS) -- RDKit only.
    ("ester_hydrolysis", "[CX3](=O)[OX2][#6]", "[CX3](=O)[OX2H1]"),
    ("amide_hydrolysis", "[CX3](=O)[NX3]", "[CX3](=O)[OX2H1]"),
]


def classify(reaction: Reaction) -> str:
    """Guess the reaction class. Requires RDKit; otherwise raises."""
    if reaction.reaction_class:
        return reaction.reaction_class
    if not HAVE_RDKIT:  # pragma: no cover
        raise UnknownReactionClass(
            "RDKit is not installed, so the reaction class cannot be guessed. "
            "Construct Reaction(smiles, reaction_class=...) with one of: "
            + ", ".join(sorted(MECHANISM_TABLE))
        )
    react = Chem.MolFromSmiles(reaction.reactants)  # pragma: no cover
    prod = Chem.MolFromSmiles(reaction.products)  # pragma: no cover
    if react is None or prod is None:  # pragma: no cover
        raise ValueError(f"could not parse {reaction.smiles!r}")
    for name, r_smarts, p_smarts in _CLASS_PATTERNS:  # pragma: no cover
        r_pat = Chem.MolFromSmarts(r_smarts)
        p_pat = Chem.MolFromSmarts(p_smarts)
        if react.HasSubstructMatch(r_pat) and prod.HasSubstructMatch(p_pat):
            return name
    raise UnknownReactionClass(  # pragma: no cover
        f"no class matched {reaction.smiles!r}; pass reaction_class explicitly"
    )


def enumerate_mechanisms(reaction: Reaction) -> list[Mechanism]:
    """Every mechanism worth carrying forward for this reaction.

    All of them are returned. Picking one here is the failure that invalidates
    everything downstream, and it cannot be made safely without the answer.
    """
    cls = classify(reaction)
    try:
        mechanisms = MECHANISM_TABLE[cls]
    except KeyError:
        raise UnknownReactionClass(
            f"no mechanisms registered for {cls!r}. Known classes: "
            + ", ".join(sorted(MECHANISM_TABLE))
        ) from None
    for m in mechanisms:
        m.validate()
    return list(mechanisms)


def stepwise_warnings(mechanism: Mechanism) -> list[str]:
    """Constraints a stepwise path inherits that a concerted one does not."""
    if not mechanism.has_intermediate:
        return []
    rds = mechanism.steps[mechanism.rate_determining_index]
    return [
        f"{mechanism.id} is stepwise ({len(mechanism.steps)} steps): there is no "
        "single transition state, so one TS record per step is required.",
        f"{mechanism.id}: rate-determining step is {rds.name!r}; design "
        "complementarity to that transition state, not to the first one.",
        f"{mechanism.id}: cap stabilisation of the intermediate. Over-stabilising "
        "it builds a thermodynamic sink and costs turnover.",
    ]
