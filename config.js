// The only file to edit when the paper changes status. Empty values are hidden on the page.
window.PAGE = {
  // Shown in the tag above the title.
  venue: 'Accepted at ICLR 2027',
  // The page of the film: what the share buttons of the player send.
  film: 'https://prot10.github.io/boldflow/film/',
  // An empty link shows its button as "soon".
  links: { OpenReview: 'https://openreview.net/forum?id=JdSRS0BDoS', GitHub: 'https://github.com/Prot10/boldflow', arXiv: 'https://arxiv.org/abs/2612.43488' },
  // Icons after an author's name: a globe for `web`, the LinkedIn mark for `linkedin`. An empty value shows no icon.
  people: {
    'Andrea Protani': { web: 'https://andreaprotani.com', linkedin: 'https://www.linkedin.com/in/andrea-protani/' },
    'Riccardo Taiello': { web: '', linkedin: 'https://www.linkedin.com/in/riccardo-taiello/' },
    'Paolo Cacace': { web: '', linkedin: 'https://www.linkedin.com/in/paolocacace1999/' },
    'Marc Molina Van Den Bosch': { web: 'https://molinamarcvdb.github.io/', linkedin: 'https://www.linkedin.com/in/marc-molina-6788b8181/' },
    'Miguel A. Gonzalez Ballester': { web: '', linkedin: 'https://www.linkedin.com/in/miguelangelgonzalez' },
    'Luigi Serio': { web: '', linkedin: 'https://www.linkedin.com/in/luigiserio/' },
  },
  bibtex: `@inproceedings{protani2027boldflow,
  title  = {BOLDFlow: Network-Level Recovery of fMRI Connectivity from EEG via Conditional Flow Matching},
  author = {Protani, Andrea and Taiello, Riccardo and Cacace, Paolo and Molina Van Den Bosch, Marc and Gonzalez Ballester, Miguel A. and Serio, Luigi},
  booktitle = {International Conference on Learning Representations},
  year   = {2027}
}`,
};
