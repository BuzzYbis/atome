# Roadmap 

We define here the roadmap of the project. 

## Milestone: 

- Functioning simulation of a reactor. 
- Adding reactor types to the possible simulations. 
- Proving OxCaml (using Rocq) parts to ensure safety inside our simulations.
- Rework part of the math kernels in Rust with proving those using Creusot. 

## Functioning simulation of a reactor

- Foundations: SI units module, array layouts using BigArray...
- ENDF/B: Parse ENDF/B files to input real physics into our layout.  
- Thermal-Hydraulics: pure mathematical Laplacian solver. 
- Neutronics: Monte-Carlo implementation for neutronics simulations. 
- Resonance: Doppler broadening (updating our ENDF data taking TH computaiton). 
- Depletion: Solve depletion equations using CRAM. 
- Orchestrator: Use Picard-JFNK method to orchestrate our simulation. 
