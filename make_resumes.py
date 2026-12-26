"""8 Milestone 1 sample resumes + 92 synthetic ones = 100."""
import random, shutil
from pathlib import Path
random.seed(7)
skills = "React TypeScript JavaScript Node.js Python AWS Docker GraphQL Java SQL Redux Kubernetes".split()
shutil.copytree("sample_resumes", "resumes", dirs_exist_ok=True)
for n in range(92):
    name = "Jane Mehta" if n == 0 else f"Candidate {n:03}"
    s = ["React", "TypeScript", "Redux"] if n == 0 else random.sample(skills, 5)
    y = 4 if n == 0 else random.randint(0, 10)
    Path(f"resumes/c{n:03}.txt").write_text(
        f"Name: {name}\nExperience: {y} years\nSkills: {', '.join(s)}\n"
        f"Projects: Built a production application using {s[0]} and {s[1]}.\n")
