const {czytaj}=require('./czytnik.js');const fs=require('fs');
console.log(JSON.stringify(JSON.parse(fs.readFileSync(process.argv[2],'utf8')).map(z=>czytaj(z.text))));
