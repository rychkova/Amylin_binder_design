import os
from pdbfixer import PDBFixer
from openmm.app import PDBFile, ForceField, Simulation, Modeller, NoCutoff
from openmm import LangevinMiddleIntegrator, LocalEnergyMinimizer
from openmm.unit import kilojoules_per_mole, kelvin, picosecond


def openmm_relax_pdb(input_pdb: str, output_pdb: str, tolerance: float = 10.0) -> float:
    """
    Relaxes an AF2 complex structure using AMBER14 + OBC2 implicit solvent.

    AF2 outputs heavy atoms only and lacks terminal capping atoms (OXT etc.).
    PDBFixer adds missing heavy atoms and terminal groups first, then
    Modeller.addHydrogens() completes the hydrogen network before minimisation.

    Returns the final potential energy in kJ/mol.
    """
    # 1. Fix missing heavy atoms and chain termini
    fixer = PDBFixer(filename=input_pdb)
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    forcefield = ForceField('amber14-all.xml', 'implicit/obc2.xml')

    # 2. Add hydrogens at pH 7
    modeller = Modeller(fixer.topology, fixer.positions)
    modeller.addHydrogens(forcefield, pH=7.0)

    # 3. Build system and minimise
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod = NoCutoff,
        constraints     = None,
    )

    integrator = LangevinMiddleIntegrator(300 * kelvin, 1 / picosecond, 0.004 * picosecond)
    simulation = Simulation(modeller.topology, system, integrator)
    simulation.context.setPositions(modeller.positions)

    print(f"  Minimizing {os.path.basename(input_pdb)}…")
    LocalEnergyMinimizer.minimize(simulation.context, tolerance=tolerance)

    state               = simulation.context.getState(getPositions=True, getEnergy=True)
    minimized_positions = state.getPositions()
    potential_energy    = state.getPotentialEnergy().value_in_unit(kilojoules_per_mole)

    with open(output_pdb, 'w') as fh:
        PDBFile.writeFile(simulation.topology, minimized_positions, fh)

    return potential_energy
