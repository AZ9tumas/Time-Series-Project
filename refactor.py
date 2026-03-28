import os

file_path = 'app.py'
with open(file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
skip = False
in_css = False
in_header = False
in_sidebar = False
in_footer = False
in_stock_card = False

for i, line in enumerate(lines):
    if 'from datetime import datetime, timedelta' in line:
        new_lines.append(line)
        new_lines.append('from src.ui import apply_custom_styling, render_main_header, render_sidebar_header, render_footer, render_stock_info_card\n')
        new_lines.append('from src.models import train_moving_average, train_auto_arima, train_sarima\n')
        continue
        
    if line.startswith('# Custom styling'):
        new_lines.append('# Custom styling with better readability\n')
        new_lines.append('apply_custom_styling()\n')
        in_css = True
        continue
    if in_css and line.startswith('""", unsafe_allow_html=True)'):
        in_css = False
        continue
    if in_css:
        continue
        
    if line.startswith('# Title with emoji'):
        new_lines.append('# Main Title Header\n')
        new_lines.append('render_main_header()\n')
        in_header = True
        continue
    if in_header and line.startswith('""", unsafe_allow_html=True)'):
        in_header = False
        continue
    if in_header:
        continue
        
    if line.startswith('# Sidebar for navigation'):
        new_lines.append('# Sidebar for navigation and stock selection\n')
        new_lines.append('render_sidebar_header()\n')
        in_sidebar = True
        continue
    if in_sidebar and line.startswith('""", unsafe_allow_html=True)'):
        in_sidebar = False
        continue
    if in_sidebar:
        continue

    # Stock info card skip
    if line.startswith("st.markdown(f\"\"\"") and i+1 < len(lines) and "<div style='background: linear-gradient(" in lines[i+1]:
        new_lines.append('render_stock_info_card(selected_stock, current_price, price_change, price_change_color, price_change_arrow, date_str, len(data))\n')
        in_stock_card = True
        continue
    if in_stock_card and line.startswith('""", unsafe_allow_html=True)'):
        in_stock_card = False
        continue
    if in_stock_card:
        continue
        
    # Model replacements
    if 'preds_ma = []' in line and 'for i in range(len(valid_set))' in lines[i+1]:
        new_lines.append('                    preds_ma, rms_ma, mae_ma = train_moving_average(train_set, valid_set)\n')
        skip = True
        continue
    
    if skip and 'mae_ma = np.mean(np.abs' in line:
        skip = False
        continue
        
    if 'model_arima = auto_arima' in line:
        new_lines.append("                    forecast_arima, rms_arima, mae_arima = train_auto_arima(train_set, valid_set)\n")
        skip = True
        continue
        
    if skip and 'mae_arima = np.mean(np.abs' in line:
        skip = False
        continue
        
    if 'model_sarima = SARIMAX' in line:
        new_lines.append("                    forecast_sarima, rms_sarima, mae_sarima = train_sarima(train_set, valid_set)\n")
        skip = True
        continue
    
    if skip and 'mae_sarima = np.mean(np.abs' in line:
        skip = False
        continue
        
    if not skip and line.startswith('# Footer'):
        new_lines.append('# Footer\n')
        new_lines.append('render_footer()\n')
        in_footer = True
        continue
    if in_footer and line.startswith(')'):
        # We need to skip the closing parenthesis of st.markdown
        in_footer = False
        continue
    if in_footer:
        continue

    if not skip:
        new_lines.append(line)

with open(file_path, 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print("Refactored app.py successfully!")
