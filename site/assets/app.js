
(function(){
  const input = document.getElementById('paper-search');
  if(input){
    input.addEventListener('input', function(){
      const q = this.value.toLowerCase();
      document.querySelectorAll('[data-search]').forEach(el=>{
        const txt = el.getAttribute('data-search').toLowerCase();
        el.style.display = txt.includes(q) ? '' : 'none';
      });
      document.querySelectorAll('.field-section').forEach(sec=>{
        const visible = Array.from(sec.querySelectorAll('[data-search]')).some(e=>e.style.display!=='none');
        sec.style.display = visible ? '' : 'none';
      });
    });
  }
  const toggle = document.getElementById('theme-toggle');
  if(toggle){
    toggle.addEventListener('click', ()=>{
      document.body.classList.toggle('light');
    });
  }
})();
