"""Assemble site/ for static hosting (Vercel, Netlify, any web server):
  site/index.html        the essay (written by hand)
  site/simulation.html   the interactive simulation (copied from index.html)
  site/explainer.html    how the model works (copied from explainer.html)
  site/img/*.svg         figures (site_figs.py)
Links between the three pages are rewritten to relative addresses so the folder works anywhere."""
import shutil
PAGES = 'https://havensguide.github.io/PublicGroceryABM'
sim = open('index.html').read().replace(PAGES + '/explainer.html', 'explainer.html')
sim = sim.replace('<nav class="links">', '<nav class="links"><a href="./">The essay</a>', 1)
open('site/simulation.html', 'w').write(sim)
exp = open('explainer.html').read().replace(PAGES + '/', 'simulation.html')
exp = exp.replace('<nav class="toc">', '<nav class="toc"><a href="./">The essay</a>', 1)
open('site/explainer.html', 'w').write(exp)
print('site/ ready')
