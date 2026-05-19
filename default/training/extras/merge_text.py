from default import config

input_dir = config.INTERMEDIATE_TXT_DIR
output_file = config.DATA_DIR / "intermediate" / "juntos.txt"

# Make sure the destination folder exists (just in case)
output_file.parent.mkdir(parents=True, exist_ok=True)

# Counter to track how many files we have processed
archivos_procesados = 0

# Open the output file in write mode ('w') with UTF-8 encoding
with open(output_file, 'w', encoding='utf-8') as outfile:
    
    # Find all .txt files inside the input folder
    for txt_file in input_dir.glob("*.txt"):
        try:
            # Read each individual file
            with open(txt_file, 'r', encoding='utf-8') as infile:
                contenido = infile.read()
                
                # Write a separator with the file name so everything doesn't get mixed together
                outfile.write(f"\n\n{'='*50}\n")
                outfile.write(f"--- INICIO DE INFORME: {txt_file.name} ---\n")
                outfile.write(f"{'='*50}\n\n")
                
                # Write the file contents
                outfile.write(contenido)
                
                archivos_procesados += 1
                print(f"✅ Procesado: {txt_file.name}")
                
        except Exception as e:
            print(f"❌ Error al procesar {txt_file.name}: {e}")

print(f"\n🎉 ¡Listo! Se han combinado {archivos_procesados} archivos en:\n{output_file}")