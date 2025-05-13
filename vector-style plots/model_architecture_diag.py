from graphviz import Digraph

dot = Digraph(comment='UAV Obstacle Detection Model Flow')
dot.attr(rankdir='LR')

dot.node('A', 'Raw UAV Sensor Data')
dot.node('B', 'Feature Engineering\n(acc & gyro magnitude)')
dot.node('C', 'Standardization')
dot.node('D', 'Train/Test Split')
dot.node('E', 'Model Training\n(LogReg / RF / XGBoost)')
dot.node('F', 'Evaluation & Visualization')

dot.edges(['AB', 'BC', 'CD', 'DE', 'EF'])

dot.render('uav_model_flowchart', format='pdf', cleanup=True)
